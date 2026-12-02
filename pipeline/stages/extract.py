"""
The extract stage: raw crawl output to structured battle records.

What the stage does per battle is: parse the infobox deterministically, map
the Wikidata entity, run the LLM over the article body and any fetched
citations, then merge the four into one record. Structured sources win
scalar fields; every troop number survives as its own report.

The prompt, the output schema, the provider, the model and the batch size
all come from ``agents/extract.yaml`` at run time. Nothing about the
extraction is hardcoded here, so changing what the model is asked is a spec
edit, and the request hash the LLM layer caches on moves with it.

Failure policy follows the project rule. A configuration problem -- an
unknown provider, a missing API key -- raises, because every article in the
batch would fail the same way. An extraction problem flags the battle for
review and the batch continues.

Inputs, laid down by the crawl stage:

- ``data/raw/battles_html/<Title>-<hash>.html`` -- one rendered article per
  battle, named by :func:`pipeline.crawlers.wikipedia.article_filename`. A
  ``.wikitext`` sibling is preferred when one exists, because the template
  names the infobox variant and the campaignboxes are readable.
- ``data/raw/citations/<Title>-<hash>.jsonl`` -- the same stem, one JSON
  object per fetched citation.
- ``data/raw/wikidata/<QID>.json`` -- keyed by entity, not by article, so
  entities are joined back to their battle through their ``enwiki``
  sitelink.
- ``data/raw/dbpedia/<Title>-<hash>.json`` -- the same stem as the
  article, since DBpedia resources are keyed by Wikipedia title, so this
  one needs no index to join.
"""

from __future__ import annotations

import json
import re
from collections.abc import Sequence
from dataclasses import dataclass, field, replace
from pathlib import Path
from typing import Any, Final
from urllib.parse import quote, unquote, urlsplit

import structlog

from pipeline.crawlers.wikipedia import article_filename
from pipeline.extractors import (
    ArticleExtraction,
    BattleExtraction,
    ExtractionFailure,
    ExtractWriteCounts,
    SourceExtraction,
    build_passages,
    drop_repeated_passages,
    extract_from_passages,
    iter_batches,
    map_entity,
    map_resource,
    merge_battle,
    parse_article_infobox,
    to_jsonable,
    write_battle_isolated,
)
from pipeline.extractors.article import DEFAULT_MAX_PASSAGE_CHARS
from pipeline.extractors.derived_sum import log_tally, reset_tally
from pipeline.extractors.infobox import parse_article_infobox_parts
from pipeline.extractors.outcome import (
    OUTCOME_LEAD_MAX_CHARS,
    OUTCOME_STAGE,
    OutcomePass,
    lead_excerpt,
    needs_outcome_request,
    resolve_outcome,
)
from pipeline.extractors.override_apply import (
    apply_extract_overrides,
    carries_override,
    outcome_override_slugs,
    split_parts_by_slug,
)
from pipeline.extractors.split import SplitPart, child_slug
from pipeline.extractors.store import reserve_battle_id, retire_battle
from pipeline.llm import LLMService
from pipeline.overrides import (
    OverrideEntry,
    OverrideReport,
    clear_report,
    load_overrides,
    manual_source_id,
    overrides_path,
)
from pipeline.paths import data_path
from pipeline.stages.base import StageContext, StageOutcome

__all__ = [
    "RawBattle",
    "SplitRetireError",
    "discover_battles",
    "extract_battle",
    "extract_split_battle",
    "run",
]

logger = structlog.get_logger()


def default_processed_root() -> Path:
    """Return the processed-data directory under the current data root."""
    return data_path("processed")


def default_raw_root() -> Path:
    """Return the raw-data directory under the current data root."""
    return data_path("raw")


_ARTICLE_DIR: Final[str] = "battles_html"
_WIKIDATA_DIR: Final[str] = "wikidata"
_CITATIONS_DIR: Final[str] = "citations"
_DBPEDIA_DIR: Final[str] = "dbpedia"
_CRAWL_STATE_FILE: Final[str] = "crawl_state.json"

_WIKIPEDIA_ARTICLE_PREFIX: Final[str] = "https://en.wikipedia.org/wiki/"
_WIKIDATA_ENTITY_PREFIX: Final[str] = "https://www.wikidata.org/wiki/"
_DBPEDIA_RESOURCE_PREFIX: Final[str] = "http://dbpedia.org/resource/"
_QID_RE: Final = re.compile(r"^Q\d+$")

# A fetched citation shorter than this is a page title or a cookie banner, not
# a source that discusses the battle.
_MIN_CITATION_CHARS: Final[int] = 40

# A run cut short by --limit writes its processed files under this suffix, so
# that a smoke test cannot overwrite the full corpus's outputs.
_LIMITED_SUFFIX: Final[str] = ".limited"

# Preferred first: mwparserfromhell reads templates, so a wikitext sibling
# gives a better infobox than the rendered HTML the crawl stage stores.
_ARTICLE_SUFFIXES: Final[tuple[str, ...]] = (".wikitext", ".wiki", ".txt", ".html", ".htm")
_HTML_SUFFIXES: Final[tuple[str, ...]] = (".html", ".htm")

# article_filename appends a 10-character digest of the URL to a sanitised
# title, because sanitising can map two articles onto one name. Stripping it
# back off recovers a readable battle name.
_URL_DIGEST_RE: Final = re.compile(r"-[0-9a-f]{10}$")

_TITLE_TAG_RE: Final = re.compile(r"<title[^>]*>(?P<title>.*?)</title>", re.IGNORECASE | re.DOTALL)


@dataclass
class RawBattle:
    """The raw files the crawl stage left for one battle."""

    slug: str
    article_path: Path | None = None
    wikidata_path: Path | None = None
    dbpedia_path: Path | None = None
    citation_paths: list[Path] = field(default_factory=list)
    title: str = ""
    wikipedia_url: str = ""

    @property
    def name(self) -> str:
        """A human-readable battle name.

        Returns:
            The title read from the article when there was one, otherwise the
            slug with the crawl stage's URL digest and underscores removed.
        """
        if self.title:
            return self.title
        return _URL_DIGEST_RE.sub("", self.slug).replace("_", " ").strip()

    @property
    def article_ref(self) -> str:
        """The canonical Wikipedia URL of the article, for provenance.

        Returns:
            The URL the crawl stage fetched when it is known, otherwise one
            rebuilt from the article title. The local file path is never
            used: ``sources.url`` is a citation, and a path on one machine
            is not one.
        """
        if self.wikipedia_url:
            return self.wikipedia_url
        return f"{_WIKIPEDIA_ARTICLE_PREFIX}{quote(self.name.replace(' ', '_'), safe='_(),:')}"

    @property
    def dbpedia_ref(self) -> str:
        """The DBpedia resource URI that mirrors the article."""
        return _DBPEDIA_RESOURCE_PREFIX + self.article_ref.rsplit("/wiki/", 1)[-1]

    @property
    def article_is_html(self) -> bool:
        """Whether the stored article is rendered HTML rather than wikitext."""
        return self.article_path is not None and self.article_path.suffix.lower() in _HTML_SUFFIXES


def _article_title(raw: str) -> str:
    """Read a battle name out of a stored article.

    Args:
        raw: The article's stored text.

    Returns:
        The page title with Wikipedia's suffix removed, or an empty string.
    """
    match = _TITLE_TAG_RE.search(raw[:8000])
    if match is None:
        return ""
    title = re.sub(r"\s+", " ", match.group("title")).strip()
    return re.sub(r"\s*[-–—]\s*Wikipedia\s*$", "", title).strip()


def _article_key(url: str) -> str:
    """Reduce an English Wikipedia URL to a spelling-independent identity.

    ``article_filename`` hashes the raw URL, so the same article reached as
    ``http://.../Battle_of_X_%281809%29`` and ``https://.../Battle_of_X_(1809)``
    gets two slugs. The key ignores scheme, host, percent-encoding, spaces
    versus underscores and fragments.

    Args:
        url: An article URL, encoded or literal.

    Returns:
        ``https://en.wikipedia.org`` plus the decoded path with underscores.
    """
    path = unquote(urlsplit(url).path).replace(" ", "_")
    return f"https://en.wikipedia.org{path}"


def _wikidata_index(
    wikidata_dir: Path, article_slugs: dict[str, str] | None = None
) -> dict[str, Path]:
    """Map each Wikidata entity file onto the article slug it belongs to.

    Wikidata files are keyed by Q-id, not by article, so the join runs
    through the entity's ``enwiki`` sitelink. Sitelinks use literal
    characters while crawled URLs are often percent-encoded, so the sitelink
    is matched to the crawled article by normalised URL rather than by
    ``article_filename`` of the raw string. An entity matching no crawled
    article falls back to the filename rule and becomes a Wikidata-only
    battle. An entity with no English sitelink is skipped.

    Args:
        wikidata_dir: The ``data/raw/wikidata`` directory.
        article_slugs: Normalised article key to the slug of the crawled
            article, as built from the crawl state. Empty or None disables
            the match.

    Returns:
        Article slug to entity file.
    """
    index: dict[str, Path] = {}
    known = article_slugs or {}
    unmatched: list[str] = []

    for path in sorted(wikidata_dir.glob("*.json")):
        payload = _read_json(path)
        if payload is None:
            continue
        for url in _enwiki_urls(payload):
            slug = known.get(_article_key(url))
            if slug is None:
                unmatched.append(url)
                slug = Path(article_filename(url)).stem
            index[slug] = path

    if unmatched:
        logger.info(
            "wikidata_entities_without_article",
            count=len(unmatched),
            sample=unmatched[:5],
        )
    return index


def _crawl_urls(raw_root: Path) -> dict[str, str]:
    """Map article slugs onto the URLs the crawl stage fetched them from.

    The slug is a sanitised title plus a hash of the URL, so it cannot be
    turned back into a URL; the crawl state remembers the pairing.

    Args:
        raw_root: The ``data/raw`` directory.

    Returns:
        Article slug to URL. Empty when there is no readable crawl state.
    """
    state = _read_json(raw_root / _CRAWL_STATE_FILE)
    urls = state.get("battle_urls") if state else None
    if not isinstance(urls, list):
        return {}
    return {Path(article_filename(str(u))).stem: str(u) for u in urls if u}


def _enwiki_urls(payload: dict[str, Any]) -> list[str]:
    """List the English Wikipedia URLs a Wikidata payload points at.

    Args:
        payload: A ``wbgetentities`` response or a bare entity.

    Returns:
        Article URLs, one per entity carrying an ``enwiki`` sitelink.
    """
    entities = payload.get("entities")
    candidates = list(entities.values()) if isinstance(entities, dict) and entities else [payload]

    urls: list[str] = []
    for entity in candidates:
        if not isinstance(entity, dict):
            continue
        sitelinks = entity.get("sitelinks")
        if not isinstance(sitelinks, dict):
            continue
        entry = sitelinks.get("enwiki")
        if not isinstance(entry, dict):
            continue
        if entry.get("url"):
            urls.append(str(entry["url"]))
        elif entry.get("title"):
            title = str(entry["title"]).replace(" ", "_")
            urls.append(f"https://en.wikipedia.org/wiki/{title}")

    return urls


def discover_battles(raw_root: Path | None = None) -> list[RawBattle]:
    """Find every battle with raw data on disk.

    Args:
        raw_root: The ``data/raw`` directory the crawl stage writes to.

    Returns:
        One record per battle, sorted by slug, each pointing at whichever of
        the article, Wikidata and citation files exist. A battle with only
        some of them is still returned: the extractors handle a missing
        source and the merger logs it.
    """
    if raw_root is None:
        raw_root = default_raw_root()
    battles: dict[str, RawBattle] = {}

    article_dir = raw_root / _ARTICLE_DIR
    if article_dir.is_dir():
        for path in sorted(article_dir.iterdir()):
            if path.suffix.lower() not in _ARTICLE_SUFFIXES or not path.is_file():
                continue
            entry = battles.setdefault(path.stem, RawBattle(slug=path.stem))
            current = entry.article_path
            if current is None or _ARTICLE_SUFFIXES.index(
                path.suffix.lower()
            ) < _ARTICLE_SUFFIXES.index(current.suffix.lower()):
                entry.article_path = path

    citations_dir = raw_root / _CITATIONS_DIR
    if citations_dir.is_dir():
        for path in sorted(citations_dir.glob("*.jsonl")):
            battles.setdefault(path.stem, RawBattle(slug=path.stem)).citation_paths.append(path)

    # DBpedia resources are keyed by Wikipedia title, and the crawl stage
    # names them with the same rule as the article, so the filename stem is
    # the whole join. No sitelink index is needed, unlike Wikidata below.
    dbpedia_dir = raw_root / _DBPEDIA_DIR
    if dbpedia_dir.is_dir():
        for path in sorted(dbpedia_dir.glob("*.json")):
            battles.setdefault(path.stem, RawBattle(slug=path.stem)).dbpedia_path = path

    crawl_urls = _crawl_urls(raw_root)
    wikidata_dir = raw_root / _WIKIDATA_DIR
    if wikidata_dir.is_dir():
        matched = 0
        article_slugs = {_article_key(url): slug for slug, url in crawl_urls.items()}
        for slug, path in _wikidata_index(wikidata_dir, article_slugs).items():
            battles.setdefault(slug, RawBattle(slug=slug)).wikidata_path = path
            matched += 1
        logger.info("wikidata_entities_joined_to_articles", joined=matched)

    for battle in battles.values():
        battle.wikipedia_url = crawl_urls.get(battle.slug, "")
        if battle.article_path is None:
            continue
        head = _read_text(battle.article_path)
        if head:
            battle.title = _article_title(head)

    return [battles[slug] for slug in sorted(battles)]


def _read_text(path: Path) -> str | None:
    """Read a file, treating an unreadable one as absent.

    Args:
        path: The file to read.

    Returns:
        Its contents, or None when it could not be read.
    """
    try:
        return path.read_text(encoding="utf-8", errors="replace")
    except OSError as exc:
        logger.warning("raw_file_unreadable", path=str(path), error=str(exc))
        return None


def _read_json(path: Path) -> dict[str, Any] | None:
    """Read a JSON file, treating a malformed one as absent.

    Args:
        path: The file to read.

    Returns:
        The decoded object, or None when it could not be read or parsed.
    """
    raw = _read_text(path)
    if raw is None:
        return None
    try:
        decoded = json.loads(raw)
    except json.JSONDecodeError as exc:
        logger.warning("raw_json_malformed", path=str(path), error=str(exc))
        return None
    return decoded if isinstance(decoded, dict) else None


def _citation_records(path: Path) -> list[dict[str, Any]]:
    """Read one battle's fetched citations from a JSON lines file.

    Args:
        path: The ``.jsonl`` file.

    Returns:
        One mapping per readable line; malformed lines are logged and skipped.
    """
    raw = _read_text(path)
    if raw is None:
        return []

    records: list[dict[str, Any]] = []
    # Split on "\n" only. str.splitlines() also breaks on U+2028, U+0085 and
    # the like, which appear unescaped inside a citation's page text and cut
    # one valid record into fragments that all fail to parse.
    for number, line in enumerate(raw.split("\n"), start=1):
        if not line.strip():
            continue
        try:
            decoded = json.loads(line)
        except json.JSONDecodeError:
            logger.warning("citation_line_malformed", path=str(path), line=number)
            continue
        if isinstance(decoded, dict):
            records.append(decoded)
    return records


def _prompt_parts(spec: dict[str, Any]) -> tuple[str, str, dict[str, Any]]:
    """Read the prompt and schema from the agent spec.

    Args:
        spec: The loaded ``agents/extract.yaml``.

    Returns:
        The system prompt, the user template and the output schema, exactly
        as the spec defines them.

    Raises:
        ValueError: If the spec defines no prompt. Running the LLM pass with
            an improvised prompt would produce data that does not match what
            the spec says was asked, which is worse than not running.
    """
    prompt = spec.get("prompt") or {}
    system = prompt.get("system")
    template = prompt.get("user_template")
    schema = prompt.get("output_schema")

    if not system or not template or not isinstance(schema, dict):
        raise ValueError(
            "agents/extract.yaml must define prompt.system, prompt.user_template and "
            "prompt.output_schema; the stage loads them at run time rather than "
            "carrying a copy."
        )

    return str(system), str(template), schema


def _llm_sources(
    battle: RawBattle,
    service: LLMService | None,
    *,
    system: str,
    template: str,
    schema: dict[str, Any],
    max_passage_chars: int,
    battle_id: int | None = None,
) -> ArticleExtraction:
    """Run the LLM pass over a battle's body text and citations.

    Args:
        battle: The battle's raw files.
        service: The stage's LLM service, or None to skip the pass.
        system: ``prompt.system`` from the spec.
        template: ``prompt.user_template`` from the spec.
        schema: ``prompt.output_schema`` from the spec.
        max_passage_chars: Chunk size for long articles.
        battle_id: Database id recorded on each request, when known.

    Returns:
        The extractions and the failures from every passage.
    """
    combined = ArticleExtraction()
    if service is None:
        return combined

    # Shared by the article and every citation, so a page cited ten times, or
    # archived under ten URLs, is put to the model once per battle.
    seen_texts: set[str] = set()

    if battle.article_path is not None:
        raw = _read_text(battle.article_path)
        if raw:
            passages = build_passages(
                battle.name,
                raw,
                source_title=battle.name,
                max_chars=max_passage_chars,
                is_html=battle.article_is_html,
            )
            result = extract_from_passages(
                service,
                drop_repeated_passages(passages, seen_texts),
                system_prompt=system,
                user_template=template,
                json_schema=schema,
                source_ref=battle.article_ref,
                battle_id=battle_id,
            )
            combined.extractions.extend(result.extractions)
            combined.failures.extend(result.failures)

    for path in battle.citation_paths:
        for record in _citation_records(path):
            # The crawl stage records URLs it deliberately did not fetch, so
            # that the trail is complete; those rows carry no content.
            if record.get("skipped"):
                continue
            body = str(record.get("content") or record.get("text") or "")
            if not body.strip():
                continue
            passages = build_passages(
                battle.name,
                body,
                source_type="web_secondary",
                source_title=str(record.get("title") or record.get("url") or path.name),
                max_chars=max_passage_chars,
                min_chars=_MIN_CITATION_CHARS,
            )
            result = extract_from_passages(
                service,
                drop_repeated_passages(passages, seen_texts),
                system_prompt=system,
                user_template=template,
                json_schema=schema,
                source_ref=str(record.get("url") or path),
                battle_id=battle_id,
            )
            combined.extractions.extend(result.extractions)
            combined.failures.extend(result.failures)

    return combined


def _wikidata_ref(path: Path, payload: dict[str, Any]) -> str:
    """Name a Wikidata entity file by the entity's own URL.

    Args:
        path: The stored entity file, named by Q-id.
        payload: Its decoded contents.

    Returns:
        ``https://www.wikidata.org/wiki/Q...`` when the entity id is known,
        otherwise the file path, so a source is never given an empty URL.
    """
    if _QID_RE.match(path.stem):
        return f"{_WIKIDATA_ENTITY_PREFIX}{path.stem}"
    entities = payload.get("entities")
    candidates = list(entities) if isinstance(entities, dict) else [payload.get("id")]
    for candidate in candidates:
        if isinstance(candidate, str) and _QID_RE.match(candidate):
            return f"{_WIKIDATA_ENTITY_PREFIX}{candidate}"
    return str(path)


def _structured_sources(
    battle: RawBattle,
) -> tuple[list[SourceExtraction], list[ExtractionFailure]]:
    """Map a battle's Wikidata and DBpedia payloads.

    Args:
        battle: The battle's raw files.

    Returns:
        The mapped sources and a failure for each unreadable payload.
    """
    sources: list[SourceExtraction] = []
    failures: list[ExtractionFailure] = []

    if battle.wikidata_path is not None:
        payload = _read_json(battle.wikidata_path)
        if payload is None:
            failures.append(
                ExtractionFailure(
                    battle_name=battle.name,
                    source_ref=str(battle.wikidata_path),
                    status="parse_error",
                    error="wikidata payload unreadable or not a JSON object",
                )
            )
        else:
            mapped = map_entity(
                payload,
                source_ref=_wikidata_ref(battle.wikidata_path, payload),
                fallback_name=battle.name,
            )
            if mapped is not None:
                sources.append(mapped)

    if battle.dbpedia_path is not None:
        payload = _read_json(battle.dbpedia_path)
        if payload is None:
            failures.append(
                ExtractionFailure(
                    battle_name=battle.name,
                    source_ref=str(battle.dbpedia_path),
                    status="parse_error",
                    error="dbpedia payload unreadable or not a JSON object",
                )
            )
        else:
            resource = map_resource(
                payload,
                source_ref=battle.dbpedia_ref,
                fallback_name=battle.name,
            )
            if resource is not None:
                sources.append(resource)

    return sources, failures


def extract_battle(
    battle: RawBattle,
    service: LLMService | None,
    *,
    system: str,
    template: str,
    schema: dict[str, Any],
    max_passage_chars: int = DEFAULT_MAX_PASSAGE_CHARS,
    battle_id: int | None = None,
    outcome_pass: OutcomePass | None = None,
    outcome_overridden: bool = False,
) -> BattleExtraction:
    """Extract and merge every source for one battle.

    Args:
        battle: The battle's raw files.
        service: The stage's LLM service, or None to run the deterministic
            extractors only.
        system: ``prompt.system`` from the spec.
        template: ``prompt.user_template`` from the spec.
        schema: ``prompt.output_schema`` from the spec.
        max_passage_chars: Chunk size for long articles.
        battle_id: Database id to record on the LLM requests, when known.
        outcome_pass: The targeted outcome request, or None to leave a battle
            the deterministic merge could not decide without an outcome.
        outcome_overridden: A manual override decides this battle's outcome, so
            the outcome request is skipped: it would defer and halt the
            pipeline for a battle that is already decided.

    Returns:
        The merged record, carrying any extraction failures so that the
        battle is flagged for review rather than silently thinned.
    """
    sources: list[SourceExtraction] = []
    failures: list[ExtractionFailure] = []

    if battle.article_path is not None:
        raw = _read_text(battle.article_path)
        if raw:
            infobox = parse_article_infobox(
                raw,
                is_html=battle.article_is_html,
                source_ref=battle.article_ref,
                source_title=battle.name,
            )
            if infobox is not None:
                sources.append(infobox)

    structured, structured_failures = _structured_sources(battle)
    sources.extend(structured)
    failures.extend(structured_failures)

    llm_result = _llm_sources(
        battle,
        service,
        system=system,
        template=template,
        schema=schema,
        max_passage_chars=max_passage_chars,
        battle_id=battle_id,
    )
    sources.extend(llm_result.extractions)
    failures.extend(llm_result.failures)

    merged = merge_battle(battle.slug, sources, failures=failures, fallback_name=battle.name)

    if outcome_pass is not None and not outcome_overridden and needs_outcome_request(merged):
        status = resolve_outcome(
            merged,
            outcome_pass,
            lead=_article_lead(battle, outcome_pass.max_lead_chars),
            battle_id=battle_id,
        )
        logger.debug("outcome_request_resolved", slug=battle.slug, status=status)

    return merged


def extract_split_battle(battle: RawBattle, parts: Sequence[SplitPart]) -> list[BattleExtraction]:
    """Extract an article that a ``battle_split`` override divides into battles.

    Each part becomes its own record, keyed ``<parent slug>#<part key>``. The
    infobox is read once per part (see ``pipeline.extractors.split`` for how
    its lines are routed), and the Wikidata and DBpedia sources contribute
    only their article-level facts: the parent's Q-id is dropped, because it
    names the combined engagement, not either part.

    The LLM body pass is not run. Its output would describe the whole article
    and be attached to every part, which is the conflation the split removes,
    and a passage request per part would be a prompt this pipeline has no
    answers for. The outcome request is skipped for the same reason; the
    infobox result is inherited by each part, and an ``outcome`` override on a
    child slug replaces it.

    Args:
        battle: The parent article's raw files.
        parts: The battles the article is split into.

    Returns:
        One merged record per part, in the parts' order.
    """
    infobox_parts: dict[str, SourceExtraction] = {}
    raw = _read_text(battle.article_path) if battle.article_path is not None else None
    if raw:
        found = parse_article_infobox_parts(
            raw,
            is_html=battle.article_is_html,
            parts=parts,
            source_ref=battle.article_ref,
            source_title=battle.name,
        )
        infobox_parts = found or {}
    if not infobox_parts:
        logger.warning("extract_split_without_infobox", slug=battle.slug)

    shared, failures = _structured_sources(battle)
    children: list[BattleExtraction] = []
    for part in parts:
        sources = [infobox_parts[part.key]] if part.key in infobox_parts else []
        sources.extend(
            replace(src, facts=replace(src.facts, name=part.name, wikidata_id=None))
            for src in shared
        )
        merged = merge_battle(
            child_slug(battle.slug, part), sources, failures=failures, fallback_name=part.name
        )
        merged.name = part.name
        merged.notes.append(
            f"battle_split: '{part.heading}' part of {battle.slug}; infobox lines naming no part, "
            "and the article body, are not attributed to it"
        )
        children.append(merged)
    return children


def _article_lead(battle: RawBattle, max_chars: int) -> str:
    """Read the opening of a battle's article for the outcome prompt.

    Args:
        battle: The battle's raw files.
        max_chars: Cap on the excerpt.

    Returns:
        The excerpt, or an empty string when there is no readable article.
    """
    if battle.article_path is None:
        return ""
    raw = _read_text(battle.article_path)
    if not raw:
        return ""
    return lead_excerpt(raw, is_html=battle.article_is_html, max_chars=max_chars)


def _write_jsonl(path: Path, rows: list[dict[str, Any]]) -> None:
    """Write rows to a JSON lines file, creating the directory if needed.

    Args:
        path: The destination file.
        rows: The rows to write.
    """
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8") as handle:
        for row in rows:
            handle.write(json.dumps(row, ensure_ascii=False))
            handle.write("\n")
    logger.info("processed_file_written", path=str(path), rows=len(rows))


def _write_outputs(
    battles: list[BattleExtraction], processed_root: Path, *, suffix: str = ""
) -> None:
    """Write the stage's four processed files.

    Args:
        battles: Every merged battle from this run.
        processed_root: The ``data/processed`` directory.
        suffix: Inserted before ``.jsonl``. A run restricted by ``--limit``
            passes one so the files downstream stages read are left alone.
    """
    battle_rows: list[dict[str, Any]] = []
    commander_rows: list[dict[str, Any]] = []
    troop_rows: list[dict[str, Any]] = []
    casualty_rows: list[dict[str, Any]] = []

    for battle in battles:
        battle_rows.append(
            {
                "slug": battle.slug,
                "name": battle.name,
                **to_jsonable(battle.facts),
                "sides": [
                    {
                        "label": s.label,
                        "aliases": s.aliases,
                        "polity": s.polity,
                        "outcome": s.outcome,
                    }
                    for s in battle.sides
                ],
                "disagreements": [to_jsonable(d) for d in battle.disagreements],
                "missing": [to_jsonable(m) for m in battle.missing],
                "failures": [to_jsonable(f) for f in battle.failures],
                "notes": battle.notes,
                "n_sources": battle.n_sources,
                "outcome_method": battle.outcome_method or None,
                "needs_review": battle.needs_review,
                "review_notes": battle.review_notes,
            }
        )
        for side in battle.sides:
            for commander in side.commanders:
                commander_rows.append(
                    {
                        "battle_slug": battle.slug,
                        "battle_name": battle.name,
                        **to_jsonable(commander),
                    }
                )
            for report in side.troop_reports:
                troop_rows.append({"battle_slug": battle.slug, **to_jsonable(report)})
            for casualty in side.casualty_reports:
                casualty_rows.append({"battle_slug": battle.slug, **to_jsonable(casualty)})

    _write_jsonl(processed_root / f"battles{suffix}.jsonl", battle_rows)
    _write_jsonl(processed_root / f"commanders_raw{suffix}.jsonl", commander_rows)
    _write_jsonl(processed_root / f"troop_reports{suffix}.jsonl", troop_rows)
    _write_jsonl(processed_root / f"casualty_reports{suffix}.jsonl", casualty_rows)


def _build_service(spec: dict[str, Any], context: StageContext) -> LLMService | None:
    """Construct the stage's LLM service, unless the run does not need one.

    Args:
        spec: The loaded agent spec.
        context: The stage context.

    Returns:
        A configured service, or None for a dry run.

    Raises:
        LLMConfigError: If the spec's provider or credentials are unusable.
            This halts the stage deliberately: every article would fail the
            same way, and a stage that silently downgraded to infobox-only
            extraction would look like it succeeded.
    """
    if context.dry_run:
        logger.info("extract_dry_run_skipping_llm_pass")
        return None
    return LLMService.from_spec(spec, db_conn=context.db_conn)


def _build_outcome_pass(spec: dict[str, Any], context: StageContext) -> OutcomePass | None:
    """Construct the outcome request pass, unless the spec or run switches it off.

    Args:
        spec: The loaded agent spec.
        context: The stage context.

    Returns:
        The pass, or None for a dry run or a spec naming no
        ``outcome_llm_model`` or ``outcome_prompt``.

    Raises:
        ValueError: If the spec enables the pass but its prompt is incomplete.
    """
    params = spec.get("params") or {}
    prompt = spec.get("outcome_prompt") or {}
    model = params.get("outcome_llm_model")
    if context.dry_run or not model or not prompt:
        return None

    system = prompt.get("system")
    template = prompt.get("user_template")
    schema = prompt.get("output_schema")
    if not system or not template or not isinstance(schema, dict):
        raise ValueError(
            "agents/extract.yaml outcome_prompt must define system, user_template and "
            "output_schema when params.outcome_llm_model is set."
        )

    # A separate stage name sends this service's uncached requests to their own
    # batch file; the model is the outcome model, not the passage one.
    outcome_spec = {
        **spec,
        "stage": OUTCOME_STAGE,
        "params": {
            **params,
            "llm_model": model,
            "llm_max_tokens": params.get("outcome_llm_max_tokens", 1024),
        },
    }
    return OutcomePass(
        service=LLMService.from_spec(outcome_spec, db_conn=context.db_conn),
        system=str(system),
        template=str(template),
        schema=schema,
        max_lead_chars=int(params.get("outcome_lead_max_chars", OUTCOME_LEAD_MAX_CHARS)),
    )


def _attach_outcome_provenance(
    conn: Any, merged: list[BattleExtraction], outcome_entries: dict[str, OverrideEntry]
) -> None:
    """Point the sides of overridden battles at their manual citation.

    Sides extract decided itself keep ``outcome_source_id`` None, which the
    write turns into a NULL ``outcome_source``, so a removed override leaves
    no stale provenance.

    Args:
        conn: An open database connection.
        merged: This run's battles, after the overrides were applied.
        outcome_entries: The applied outcome entries by battle slug.
    """
    for battle in merged:
        entry = outcome_entries.get(battle.slug)
        if entry is None:
            continue
        source: int | None = None
        try:
            # A savepoint: a failed insert would otherwise abort the shared
            # transaction and lose every battle write after it.
            with conn.begin_nested():
                source = manual_source_id(conn, entry)
        except Exception as exc:
            logger.error(
                "extract_override_provenance_failed",
                id=entry.id,
                error=str(exc)[:300],
                error_type=type(exc).__name__,
            )
        for side in battle.sides:
            side.outcome_source_id = source


class SplitRetireError(RuntimeError):
    """A split article's parent row could not be removed."""


def _retire_split_parents(conn: Any, slugs: Sequence[str], counts: ExtractWriteCounts) -> None:
    """Remove the parent rows of split articles an earlier run may have written.

    Args:
        conn: An open database connection.
        slugs: The split articles' parent slugs.
        counts: Counters to accumulate into.

    Raises:
        SplitRetireError: When any parent could not be removed. Nothing has
            been written by then, so the stage fails before a child can sit
            beside its complete parent.
    """
    failed: list[str] = []
    for slug in slugs:
        try:
            with conn.begin_nested():
                retire_battle(conn, slug, counts)
        except Exception as exc:
            logger.error(
                "extract_retire_failed",
                slug=slug,
                error=str(exc)[:300],
                error_type=type(exc).__name__,
            )
            failed.append(slug)
    if failed:
        raise SplitRetireError(
            f"could not retire the parent row of split article(s) {', '.join(failed)}; "
            "writing the children beside it would count the engagement twice"
        )


def _write_battles(
    conn: Any, merged: list[BattleExtraction], retired_slugs: Sequence[str] = ()
) -> None:
    """Write every merged battle, each inside its own savepoint.

    Records carrying an applied override go last (stable otherwise). Two
    records can resolve to one ``battles`` row, and the later write wins the
    date and outcome columns, so writing the overridden record last is what
    keeps the override's values.

    Args:
        conn: An open database connection.
        merged: This run's battles, after the overrides were applied.
        retired_slugs: Parent slugs of articles split into parts this run;
            their rows are removed before the parts are written.
    """
    counts = ExtractWriteCounts()
    cache: dict[tuple[str, str], int] = {}
    _retire_split_parents(conn, retired_slugs, counts)
    for record in sorted(merged, key=carries_override):
        # A row that will not go in is a data problem, not a reason to
        # lose the rest of the run's writes; each battle has a savepoint.
        write_battle_isolated(conn, record, counts, cache)
    logger.info("extract_rows_written", **counts.as_dict())


def run(spec: dict[str, Any], context: StageContext | None = None) -> StageOutcome | None:
    """Run the extract stage.

    In ``llm_mode: offline`` an uncached passage is deferred rather than
    extracted. The battle is flagged for review with a "pending offline
    processing" note, but no ``missing_data_log`` row is written for what the
    LLM pass would have supplied, and nothing is cached. Re-running after the
    answers are imported gives the same outputs as a run that had them.

    Args:
        spec: The loaded ``agents/extract.yaml``, with overrides applied.
        context: Shared services. Without one the stage runs against the
            default paths, skips the database writes and still produces the
            processed files.

    Returns:
        A :class:`StageOutcome` naming the batch file when requests were
        deferred, otherwise None.
    """
    ctx = context or StageContext()
    params = spec.get("params") or {}

    raw_root = Path(str(params.get("raw_root", default_raw_root())))
    processed_root = Path(str(params.get("processed_root", default_processed_root())))
    batch_size = int(params.get("batch_size", 50))
    max_passage_chars = int(params.get("max_passage_chars", DEFAULT_MAX_PASSAGE_CHARS))

    system, template, schema = _prompt_parts(spec)

    # Loaded before any work so a malformed file fails the run up front; the
    # stale report goes first so a crash leaves nothing for the gate to accept.
    overrides_file, overrides_explicit = overrides_path(params)
    overrides = load_overrides(overrides_file, required=overrides_explicit)
    # A dry run writes no rows, so it must not touch the report either: a fresh
    # one would let the gate pass on writes that never happened.
    if not ctx.dry_run:
        clear_report("extract", processed_root)
    override_entries = overrides.for_stage("extract")
    outcome_overridden_slugs = outcome_override_slugs(override_entries)
    split_parts = split_parts_by_slug(override_entries)
    retired_slugs: list[str] = []

    discovered = discover_battles(raw_root)
    output_suffix = ""
    if ctx.limit is not None:
        discovered = discovered[: ctx.limit]
        output_suffix = _LIMITED_SUFFIX
        logger.warning(
            "extract_limited_run_writes_suffixed_files",
            limit=ctx.limit,
            suffix=output_suffix,
            hint=(
                f"{data_path('processed').as_posix()}/*.jsonl are untouched; "
                "downstream stages read those"
            ),
        )

    if not discovered:
        logger.warning(
            "extract_found_no_raw_input",
            raw_root=str(raw_root),
            hint="run the crawl stage first",
        )
        return None

    reset_tally()
    service = _build_service(spec, ctx)
    outcome_pass = _build_outcome_pass(spec, ctx)
    merged: list[BattleExtraction] = []
    reserve_ids = (
        (service is not None or outcome_pass is not None)
        and ctx.db_conn is not None
        and not ctx.dry_run
    )

    for batch_number, batch in enumerate(iter_batches(discovered, batch_size), start=1):
        logger.info(
            "extract_batch_start",
            batch=batch_number,
            battles=len(batch),
            batch_size=batch_size,
        )
        for battle in batch:
            parts = split_parts.get(battle.slug.strip().casefold())
            if parts is not None:
                try:
                    children = extract_split_battle(battle, parts)
                except Exception as exc:
                    logger.error(
                        "extract_battle_failed",
                        slug=battle.slug,
                        error=str(exc),
                        error_type=type(exc).__name__,
                    )
                    continue
                # Retire the parent only once its children exist: a failed split
                # must leave the parent row alone, and the unmatched battle_split
                # entry then fails the overrides_applied gate.
                merged.extend(children)
                retired_slugs.append(battle.slug)
                continue
            battle_id = (
                reserve_battle_id(ctx.db_conn, battle.slug, battle.name) if reserve_ids else None
            )
            try:
                merged.append(
                    extract_battle(
                        battle,
                        service,
                        system=system,
                        template=template,
                        schema=schema,
                        max_passage_chars=max_passage_chars,
                        battle_id=battle_id,
                        outcome_pass=outcome_pass,
                        outcome_overridden=battle.slug.strip().casefold()
                        in outcome_overridden_slugs,
                    )
                )
            except Exception as exc:
                # One article must not take the batch down with it. The
                # battle is skipped, loudly, and the run continues.
                logger.error(
                    "extract_battle_failed",
                    slug=battle.slug,
                    error=str(exc),
                    error_type=type(exc).__name__,
                )

    report = OverrideReport("extract", overrides, limited=ctx.limit is not None)
    outcome_entries = apply_extract_overrides(merged, override_entries, report)

    _write_outputs(merged, processed_root, suffix=output_suffix)

    if ctx.db_conn is not None and not ctx.dry_run:
        _attach_outcome_provenance(ctx.db_conn, merged, outcome_entries)
        _write_battles(ctx.db_conn, merged, retired_slugs)
    else:
        logger.info("extract_database_write_skipped", dry_run=ctx.dry_run)

    if not ctx.dry_run:
        report.write(processed_root)

    outcome: StageOutcome | None = None
    deferred = 0
    batch_file = None
    if service is not None:
        batch_file = service.flush_pending()
        service.log_summary()
        deferred += service.usage.deferred
    if outcome_pass is not None:
        outcome_file = outcome_pass.service.flush_pending()
        outcome_pass.service.log_summary()
        deferred += outcome_pass.service.usage.deferred
        # The outcome file is the one worth answering on its own, so it is the
        # file the orchestrator names; the passage file stays on disk.
        batch_file = outcome_file or batch_file
    if deferred:
        outcome = StageOutcome(deferred_requests=deferred, batch_file=batch_file)

    flagged = [b for b in merged if b.needs_review]
    log_tally()
    logger.info(
        "extract_complete",
        battles=len(merged),
        flagged_for_review=len(flagged),
        troop_reports=sum(len(s.troop_reports) for b in merged for s in b.sides),
        missing_fields=sum(len(b.missing) for b in merged),
        deferred_requests=outcome.deferred_requests if outcome else 0,
    )
    return outcome
