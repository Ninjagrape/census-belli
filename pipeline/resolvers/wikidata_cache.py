"""On-disk cache for the resolve stage's Wikidata SPARQL lookups.

Every refit asked the query service the same questions and waited 10 to 25
minutes for the same answers, backing off through 502 and 429 responses on the
way. It also made resolve unstable: a live candidate whose description changed
between runs changed the LLM request's text, so an already-answered request was
deferred again. Caching the parsed answers fixes both.

The cache is one JSON file, ``<processed_root>/resolve/wikidata_cache.json``,
beside the wikilink cache. It has four namespaces, one per lookup:

* ``label``: :func:`fetch_candidates` by exact label or alias, keyed by the
  name exactly as requested.
* ``search``: :func:`fetch_candidates` with ``search=True``.
* ``kinds``: :func:`fetch_non_person_kinds`, by name. An empty string means
  "asked, no non-human item".
* ``qid``: :func:`fetch_candidates_by_qid`, by upper-case item id. ``null``
  means "asked, no human returned".

A key that was asked about and matched nothing is cached as such. A key in a
failed batch is not cached, so the next run retries it.
"""

from __future__ import annotations

import json
import os
from collections.abc import Sequence
from dataclasses import asdict
from datetime import UTC, date, datetime, timedelta
from pathlib import Path
from typing import Any, Final

import structlog

from pipeline.crawlers.fetcher import Fetcher
from pipeline.resolvers.candidates import (
    DEFAULT_BATCH_SIZE,
    fetch_candidates,
    fetch_candidates_by_qid,
    fetch_non_person_kinds,
)
from pipeline.resolvers.records import Candidate

__all__ = [
    "DEFAULT_TTL_DAYS",
    "WikidataCache",
    "cached_fetch_candidates",
    "cached_fetch_candidates_by_qid",
    "cached_fetch_non_person_kinds",
    "wikidata_cache_path",
]

logger = structlog.get_logger()

SCHEMA_VERSION: Final[int] = 1
DEFAULT_TTL_DAYS: Final[int] = 90

_CACHE_FILE: Final[str] = "wikidata_cache.json"
NAMESPACES: Final[tuple[str, ...]] = ("label", "search", "kinds", "qid")


def wikidata_cache_path(processed_root: Path) -> Path:
    """Where Wikidata lookup answers are cached.

    Args:
        processed_root: The ``data/processed`` directory.

    Returns:
        ``<processed_root>/resolve/wikidata_cache.json``.
    """
    return processed_root / "resolve" / _CACHE_FILE


def candidate_to_json(candidate: Candidate) -> dict[str, Any]:
    """Serialise a candidate to JSON-safe primitives.

    Args:
        candidate: The candidate.

    Returns:
        A dict with tuples turned into lists.
    """
    return asdict(candidate)


def candidate_from_json(raw: Any) -> Candidate:
    """Rebuild a candidate equal to the one :func:`candidate_to_json` saw.

    Args:
        raw: The dict written by :func:`candidate_to_json`.

    Returns:
        The candidate, with sequence fields restored to tuples.

    Raises:
        ValueError: If the entry is malformed. Callers treat that as a miss.
    """
    if not isinstance(raw, dict):
        raise ValueError("candidate entry is not an object")
    try:
        data = dict(raw)
        data["aliases"] = tuple(data.get("aliases", ()))
        data["occupations"] = tuple(data.get("occupations", ()))
        return Candidate(**data)
    except TypeError as exc:
        raise ValueError(f"malformed candidate entry: {exc}") from exc


class WikidataCache:
    """The loaded cache, with per-namespace hit, miss and write counts.

    Args:
        path: The JSON file.
        ttl_days: Entries older than this are refetched.
        refresh: Ignore every stored entry and overwrite it with a live answer.
        today: Override for the current date, for tests.
    """

    def __init__(
        self,
        path: Path,
        *,
        ttl_days: int = DEFAULT_TTL_DAYS,
        refresh: bool = False,
        today: date | None = None,
    ) -> None:
        self.path = path
        self.ttl_days = ttl_days
        self.refresh = refresh
        self._today = today or datetime.now(UTC).date()
        self._data: dict[str, dict[str, dict[str, Any]]] = {ns: {} for ns in NAMESPACES}
        self.hits = dict.fromkeys(NAMESPACES, 0)
        self.misses = dict.fromkeys(NAMESPACES, 0)
        self.written = dict.fromkeys(NAMESPACES, 0)
        self._load()

    def _load(self) -> None:
        """Read the file; anything unusable leaves the cache empty."""
        if not self.path.is_file():
            return
        try:
            raw: Any = json.loads(self.path.read_text(encoding="utf-8"))
        except (OSError, ValueError) as exc:
            logger.warning("wikidata_cache_unreadable", path=str(self.path), error=str(exc))
            return
        if not isinstance(raw, dict) or raw.get("version") != SCHEMA_VERSION:
            version = raw.get("version") if isinstance(raw, dict) else None
            logger.warning(
                "wikidata_cache_version_mismatch",
                path=str(self.path),
                found=version,
                expected=SCHEMA_VERSION,
            )
            return
        for ns in NAMESPACES:
            entries = raw.get(ns)
            if isinstance(entries, dict):
                self._data[ns] = {
                    str(k): v for k, v in entries.items() if isinstance(v, dict) and "value" in v
                }

    def _is_fresh(self, entry: dict[str, Any]) -> bool:
        try:
            fetched = date.fromisoformat(str(entry.get("fetched_at", "")))
        except ValueError:
            return False
        return self._today - fetched <= timedelta(days=self.ttl_days)

    def get(self, namespace: str, key: str) -> tuple[bool, Any]:
        """Look one key up, counting the hit or miss.

        Args:
            namespace: One of :data:`NAMESPACES`.
            key: The lookup key.

        Returns:
            ``(True, stored_value)`` for a fresh entry, else ``(False, None)``.
        """
        entry = self._data[namespace].get(key)
        if self.refresh or entry is None or not self._is_fresh(entry):
            self.misses[namespace] += 1
            return False, None
        self.hits[namespace] += 1
        return True, entry["value"]

    def discard_hit(self, namespace: str) -> None:
        """Turn a counted hit into a miss, for an entry that failed to decode.

        Args:
            namespace: The namespace the hit was counted in.
        """
        self.hits[namespace] -= 1
        self.misses[namespace] += 1

    def put(self, namespace: str, key: str, value: Any) -> None:
        """Store one answer, stamped with today's date.

        Args:
            namespace: One of :data:`NAMESPACES`.
            key: The lookup key.
            value: A JSON-safe answer.
        """
        self._data[namespace][key] = {"value": value, "fetched_at": self._today.isoformat()}
        self.written[namespace] += 1

    def log_stats(self) -> None:
        """Log one line per namespace that was used."""
        for ns in NAMESPACES:
            if self.hits[ns] or self.misses[ns]:
                logger.info(
                    "wikidata_cache_stats",
                    namespace=ns,
                    hits=self.hits[ns],
                    misses=self.misses[ns],
                    written=self.written[ns],
                )

    def save(self) -> None:
        """Write the file atomically (temp file, then replace), keeping old entries."""
        payload = {"version": SCHEMA_VERSION, **self._data}
        self.path.parent.mkdir(parents=True, exist_ok=True)
        tmp = self.path.with_name(self.path.name + ".tmp")
        tmp.write_text(
            json.dumps(payload, ensure_ascii=False, sort_keys=True, indent=1) + "\n",
            encoding="utf-8",
        )
        os.replace(tmp, self.path)
        logger.info("wikidata_cache_written", path=str(self.path))


async def cached_fetch_candidates(
    cache: WikidataCache | None,
    fetcher: Fetcher,
    names: Sequence[str],
    *,
    batch_size: int = DEFAULT_BATCH_SIZE,
    search: bool = False,
) -> dict[str, list[Candidate]]:
    """Run :func:`fetch_candidates`, asking the endpoint only about uncached names.

    Args:
        cache: The cache, or None to bypass it.
        fetcher: A configured fetcher.
        names: The surface forms to ask about.
        batch_size: Names per query.
        search: Use the ranked name search.

    Returns:
        Each requested name mapped to its candidates, in request order.

    Raises:
        CandidateLookupError: If every query actually sent failed.
    """
    if cache is None:
        return await fetch_candidates(fetcher, names, batch_size=batch_size, search=search)

    ns = "search" if search else "label"
    answers: dict[str, list[Candidate]] = {}
    missing: list[str] = []
    for name in dict.fromkeys(names):
        hit, stored = cache.get(ns, name)
        if hit:
            try:
                answers[name] = [candidate_from_json(c) for c in stored]
                continue
            except (ValueError, TypeError):
                cache.discard_hit(ns)
        missing.append(name)

    failed: set[str] = set()
    live = (
        await fetch_candidates(
            fetcher, missing, batch_size=batch_size, search=search, failed=failed
        )
        if missing
        else {}
    )
    for name in missing:
        found = live.get(name, [])
        answers[name] = found
        if name not in failed:
            cache.put(ns, name, [candidate_to_json(c) for c in found])
    return {name: answers[name] for name in dict.fromkeys(names)}


async def cached_fetch_non_person_kinds(
    cache: WikidataCache | None,
    fetcher: Fetcher,
    names: Sequence[str],
    *,
    batch_size: int = DEFAULT_BATCH_SIZE,
) -> dict[str, str]:
    """Run :func:`fetch_non_person_kinds`, asking only about uncached names.

    Args:
        cache: The cache, or None to bypass it.
        fetcher: A configured fetcher.
        names: Surface forms that found no human candidate.
        batch_size: Names per query.

    Returns:
        Each name that matched a non-human item, mapped to its classes.
    """
    if cache is None:
        return await fetch_non_person_kinds(fetcher, names, batch_size=batch_size)

    kinds: dict[str, str] = {}
    missing: list[str] = []
    for name in dict.fromkeys(names):
        hit, stored = cache.get("kinds", name)
        if hit and isinstance(stored, str):
            if stored:
                kinds[name] = stored
            continue
        if hit:
            cache.discard_hit("kinds")
        missing.append(name)

    failed: set[str] = set()
    live = (
        await fetch_non_person_kinds(fetcher, missing, batch_size=batch_size, failed=failed)
        if missing
        else {}
    )
    for name in missing:
        if name not in failed:
            cache.put("kinds", name, live.get(name, ""))
    kinds.update(live)
    return {name: kinds[name] for name in dict.fromkeys(names) if name in kinds}


async def cached_fetch_candidates_by_qid(
    cache: WikidataCache | None,
    fetcher: Fetcher,
    qids: Sequence[str],
    *,
    batch_size: int = DEFAULT_BATCH_SIZE,
) -> dict[str, Candidate]:
    """Run :func:`fetch_candidates_by_qid`, asking only about uncached ids.

    Args:
        cache: The cache, or None to bypass it.
        fetcher: A configured fetcher.
        qids: Item ids.
        batch_size: Ids per query.

    Returns:
        Each id for which a human is known, keyed by upper-case id.
    """
    if cache is None:
        return await fetch_candidates_by_qid(fetcher, qids, batch_size=batch_size)

    found: dict[str, Candidate] = {}
    missing: list[str] = []
    for qid in dict.fromkeys(q.upper() for q in qids):
        hit, stored = cache.get("qid", qid)
        if hit:
            try:
                if stored is not None:
                    found[qid] = candidate_from_json(stored)
                continue
            except (ValueError, TypeError):
                cache.discard_hit("qid")
        missing.append(qid)

    failed: set[str] = set()
    live = (
        await fetch_candidates_by_qid(fetcher, missing, batch_size=batch_size, failed=failed)
        if missing
        else {}
    )
    for qid in missing:
        if qid in failed:
            continue
        candidate = live.get(qid)
        cache.put("qid", qid, None if candidate is None else candidate_to_json(candidate))
    found.update(live)
    return found
