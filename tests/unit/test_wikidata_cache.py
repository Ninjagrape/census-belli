"""Unit tests for the on-disk Wikidata lookup cache.

A scripted fetcher stands in for the query service: no network, no database.
"""

from __future__ import annotations

import asyncio
import json
from datetime import date
from pathlib import Path
from typing import Any

import pytest
from structlog.testing import capture_logs

from pipeline.crawlers.fetcher import FetchResult
from pipeline.resolvers import Candidate, CandidateLookupError, PrefetchedCandidateSource
from pipeline.resolvers.wikidata_cache import (
    WikidataCache,
    cached_fetch_candidates,
    cached_fetch_candidates_by_qid,
    cached_fetch_non_person_kinds,
    candidate_from_json,
    candidate_to_json,
)

_TODAY = date(2026, 11, 28)


def _row(name: str, qid: str, label: str) -> dict[str, str]:
    return {
        "name": name,
        "person": f"http://www.wikidata.org/entity/{qid}",
        "personLabel": label,
        "personDescription": "French marshal",
        "birth": "1769-08-15T00:00:00Z",
        "death": "1821-05-05T00:00:00Z",
        "country": "France",
        "occupation": "military officer",
    }


class _Fetcher:
    """Answers each query with the rows scripted for the keys it mentions."""

    def __init__(self, rows: dict[str, list[dict[str, str]]], fail: set[str] | None = None) -> None:
        self.rows = rows
        self.fail = fail or set()
        self.queries: list[str] = []

    async def fetch_raw(self, url: str, *, params: Any = None, headers: Any = None) -> FetchResult:
        query = str((params or {}).get("query", ""))
        self.queries.append(query)
        asked = [k for k in self.rows if f'"{k}"' in query or f"wd:{k}" in query]
        if any(k in self.fail for k in asked):
            return FetchResult(url=url, status=502, error="HTTP 502", attempts=1)
        bindings = [
            {k: {"value": v} for k, v in row.items()} for key in asked for row in self.rows[key]
        ]
        text = json.dumps({"results": {"bindings": bindings}})
        return FetchResult(url=url, status=200, text=text, attempts=1)


def _cache(tmp_path: Path, **kwargs: Any) -> WikidataCache:
    return WikidataCache(tmp_path / "wikidata_cache.json", today=_TODAY, **kwargs)


def _run(coro: Any) -> Any:
    return asyncio.run(coro)


_ROWS = {"Murat": [_row("Murat", "Q1", "Joachim Murat")], "Nobody": []}


def test_a_hit_avoids_the_query(tmp_path: Path) -> None:
    first = _cache(tmp_path)
    _run(cached_fetch_candidates(first, _Fetcher(_ROWS), ["Murat"]))  # type: ignore[arg-type]
    first.save()

    fetcher = _Fetcher(_ROWS)
    second = _cache(tmp_path)
    found = _run(cached_fetch_candidates(second, fetcher, ["Murat"]))  # type: ignore[arg-type]

    assert fetcher.queries == []
    assert found["Murat"][0].qid == "Q1"
    assert second.hits["label"] == 1 and second.misses["label"] == 0


def test_a_miss_queries_and_writes_only_the_missing_names(tmp_path: Path) -> None:
    seed = _cache(tmp_path)
    _run(cached_fetch_candidates(seed, _Fetcher(_ROWS), ["Murat"]))  # type: ignore[arg-type]
    seed.save()

    rows = {**_ROWS, "Ney": [_row("Ney", "Q2", "Michel Ney")]}
    fetcher = _Fetcher(rows)
    cache = _cache(tmp_path)
    found = _run(cached_fetch_candidates(cache, fetcher, ["Murat", "Ney"]))  # type: ignore[arg-type]

    assert len(fetcher.queries) == 1
    assert '"Murat"' not in fetcher.queries[0] and '"Ney"' in fetcher.queries[0]
    assert list(found) == ["Murat", "Ney"]
    assert cache.written["label"] == 1


def test_an_empty_result_is_cached(tmp_path: Path) -> None:
    cache = _cache(tmp_path)
    _run(cached_fetch_candidates(cache, _Fetcher(_ROWS), ["Nobody"]))  # type: ignore[arg-type]
    cache.save()

    fetcher = _Fetcher(_ROWS)
    again = _run(cached_fetch_candidates(_cache(tmp_path), fetcher, ["Nobody"]))  # type: ignore[arg-type]

    assert again == {"Nobody": []}
    assert fetcher.queries == []


def test_a_failed_batch_is_not_cached_and_other_batches_are(tmp_path: Path) -> None:
    rows = {"Murat": [_row("Murat", "Q1", "Joachim Murat")], "Ney": [_row("Ney", "Q2", "Ney")]}
    cache = _cache(tmp_path)
    found = _run(
        cached_fetch_candidates(
            cache,
            _Fetcher(rows, fail={"Ney"}),  # type: ignore[arg-type]
            ["Murat", "Ney"],
            batch_size=1,
        )
    )
    cache.save()

    assert found["Ney"] == []
    stored = json.loads((tmp_path / "wikidata_cache.json").read_text("utf-8"))
    assert list(stored["label"]) == ["Murat"]

    retry = _Fetcher(rows)
    _run(cached_fetch_candidates(_cache(tmp_path), retry, ["Murat", "Ney"], batch_size=1))  # type: ignore[arg-type]
    assert len(retry.queries) == 1 and '"Ney"' in retry.queries[0]


def test_every_sent_batch_failing_raises_but_all_hits_do_not(tmp_path: Path) -> None:
    cache = _cache(tmp_path)
    with pytest.raises(CandidateLookupError):
        _run(cached_fetch_candidates(cache, _Fetcher(_ROWS, fail={"Murat"}), ["Murat"]))  # type: ignore[arg-type]
    assert cache.written["label"] == 0

    _run(cached_fetch_candidates(cache, _Fetcher(_ROWS), ["Murat"]))  # type: ignore[arg-type]
    cache.save()
    broken = _Fetcher(_ROWS, fail={"Murat"})
    assert _run(cached_fetch_candidates(_cache(tmp_path), broken, ["Murat"]))["Murat"]  # type: ignore[arg-type]


def test_an_expired_entry_is_refetched(tmp_path: Path) -> None:
    old = WikidataCache(tmp_path / "wikidata_cache.json", today=date(2026, 1, 1))
    _run(cached_fetch_candidates(old, _Fetcher(_ROWS), ["Murat"]))  # type: ignore[arg-type]
    old.save()

    fetcher = _Fetcher(_ROWS)
    _run(cached_fetch_candidates(_cache(tmp_path, ttl_days=90), fetcher, ["Murat"]))  # type: ignore[arg-type]
    assert len(fetcher.queries) == 1

    fresh = _Fetcher(_ROWS)
    _run(cached_fetch_candidates(_cache(tmp_path, ttl_days=365), fresh, ["Murat"]))  # type: ignore[arg-type]
    assert fresh.queries == []


def test_refresh_ignores_and_overwrites_entries(tmp_path: Path) -> None:
    seed = _cache(tmp_path)
    _run(cached_fetch_candidates(seed, _Fetcher(_ROWS), ["Murat"]))  # type: ignore[arg-type]
    seed.save()

    fetcher = _Fetcher({"Murat": [_row("Murat", "Q9", "Changed")]})
    cache = _cache(tmp_path, refresh=True)
    found = _run(cached_fetch_candidates(cache, fetcher, ["Murat"]))  # type: ignore[arg-type]
    cache.save()

    assert len(fetcher.queries) == 1 and found["Murat"][0].qid == "Q9"
    stored = json.loads((tmp_path / "wikidata_cache.json").read_text("utf-8"))
    assert stored["label"]["Murat"]["value"][0]["qid"] == "Q9"


@pytest.mark.parametrize(
    "content",
    ["{not json", json.dumps({"version": 0, "label": {}}), json.dumps([1, 2])],
)
def test_a_corrupt_or_old_file_degrades_to_empty_with_a_warning(
    tmp_path: Path, content: str
) -> None:
    (tmp_path / "wikidata_cache.json").write_text(content, "utf-8")
    with capture_logs() as logs:
        cache = _cache(tmp_path)
    assert any(e["log_level"] == "warning" for e in logs)

    fetcher = _Fetcher(_ROWS)
    _run(cached_fetch_candidates(cache, fetcher, ["Murat"]))  # type: ignore[arg-type]
    assert len(fetcher.queries) == 1


def test_candidate_round_trip_is_exact() -> None:
    candidate = Candidate(
        qid="Q1",
        label="Joachim Murat",
        description="marshal",
        aliases=("Murat", "Gioacchino"),
        birth_year=1767,
        death_year=1815,
        birth_slack=2,
        death_slack=1,
        country="France",
        occupations=("military officer",),
        wikipedia_url="https://en.wikipedia.org/wiki/Joachim_Murat",
        sitelinks=120,
    )
    restored = candidate_from_json(json.loads(json.dumps(candidate_to_json(candidate))))
    assert restored == candidate
    assert isinstance(restored.aliases, tuple) and isinstance(restored.occupations, tuple)


def test_cached_and_uncached_runs_give_identical_sources(tmp_path: Path) -> None:
    rows = {
        "Murat": [_row("Murat", "Q1", "Joachim Murat"), _row("Murat", "Q3", "Murat Pasha")],
        "Ney": [_row("Ney", "Q2", "Michel Ney")],
    }
    names = ["Murat", "Ney", "Nobody"]
    live = _run(cached_fetch_candidates(None, _Fetcher(rows), names))  # type: ignore[arg-type]

    cache = _cache(tmp_path)
    _run(cached_fetch_candidates(cache, _Fetcher(rows), names))  # type: ignore[arg-type]
    cache.save()
    replay = _Fetcher(rows)
    cached = _run(cached_fetch_candidates(_cache(tmp_path), replay, names))  # type: ignore[arg-type]

    assert replay.queries == []
    assert list(cached) == list(live)
    assert cached == live
    a, b = PrefetchedCandidateSource(live), PrefetchedCandidateSource(cached)
    assert a._by_name == b._by_name


def test_kinds_cache_records_names_with_no_non_person_item(tmp_path: Path) -> None:
    rows = {"Stavka": [{"name": "Stavka", "kinds": "military command"}], "Murat": []}
    cache = _cache(tmp_path)
    kinds = _run(cached_fetch_non_person_kinds(cache, _Fetcher(rows), ["Stavka", "Murat"]))  # type: ignore[arg-type]
    cache.save()
    assert kinds == {"Stavka": "military command"}

    fetcher = _Fetcher(rows)
    again = _run(cached_fetch_non_person_kinds(_cache(tmp_path), fetcher, ["Stavka", "Murat"]))  # type: ignore[arg-type]
    assert again == kinds and fetcher.queries == []


def test_qid_cache_remembers_absent_ids_and_retries_failures(tmp_path: Path) -> None:
    rows = {"Q1": [_row("", "Q1", "Joachim Murat")], "Q404": [], "Q7": [_row("", "Q7", "Seven")]}
    cache = _cache(tmp_path)
    found = _run(
        cached_fetch_candidates_by_qid(
            cache,
            _Fetcher(rows, fail={"Q7"}),  # type: ignore[arg-type]
            ["q1", "Q404", "Q7"],
            batch_size=1,
        )
    )
    cache.save()
    assert list(found) == ["Q1"]

    fetcher = _Fetcher(rows)
    again = _run(
        cached_fetch_candidates_by_qid(
            _cache(tmp_path),
            fetcher,  # type: ignore[arg-type]
            ["Q1", "Q404", "Q7"],
            batch_size=1,
        )
    )
    assert sorted(again) == ["Q1", "Q7"]
    assert len(fetcher.queries) == 1 and "wd:Q7" in fetcher.queries[0]


def test_stats_log_one_line_per_namespace(tmp_path: Path) -> None:
    cache = _cache(tmp_path)
    _run(cached_fetch_candidates(cache, _Fetcher(_ROWS), ["Murat"]))  # type: ignore[arg-type]
    with capture_logs() as logs:
        cache.log_stats()
    (line,) = [e for e in logs if e["event"] == "wikidata_cache_stats"]
    assert (line["namespace"], line["hits"], line["misses"], line["written"]) == ("label", 0, 1, 1)
