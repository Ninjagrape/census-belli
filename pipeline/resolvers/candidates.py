"""
Where candidate Wikidata entities for a commander mention come from.

Two sources implement :class:`CandidateSource`, and which one a run uses is a
spec setting rather than a code change:

``sparql``
    Asks the live Wikidata query service for humans whose label or alias
    matches a surface form. This is what ``agents/resolve.yaml`` step 1
    describes, and it is the only source that can resolve a commander whose
    battle article the crawl stage never fetched an entity for.

``local``
    Indexes the entity JSON already in ``data/raw/wikidata``. Offline,
    free, and the source the tests use. It only knows entities the crawl
    stage happened to fetch, so on a real corpus it is a supplement rather
    than a substitute.

Both are queried with *surface forms*, not with the folded keys from
:mod:`pipeline.resolvers.names`: Wikidata literals are cased and accented, so
"Jose de San Martin" would miss where "José de San Martín" hits. Folding
happens afterwards, on both sides, in the matcher.

The SPARQL side is a coroutine, :func:`fetch_candidates`, rather than a source
that reaches out per group: one HTTP client, one rate limiter and one event
loop for the whole run. It goes through the crawl stage's
:class:`~pipeline.crawlers.fetcher.Fetcher`, so it inherits the rate limiting
and the retry policy the rest of the project's HTTP already has, and what it
returns is wrapped in :class:`PrefetchedCandidateSource`.
"""

from __future__ import annotations

import json
import re
from collections.abc import Iterable, Sequence
from pathlib import Path
from typing import Any, Final, Protocol, runtime_checkable

import structlog

from pipeline.crawlers.fetcher import Fetcher
from pipeline.crawlers.wikidata import parse_sparql_bindings, qid_from_uri, run_query
from pipeline.extractors.wikidata_mapper import wikidata_time_to_date
from pipeline.resolvers.mentions import astronomical_year
from pipeline.resolvers.names import fold
from pipeline.resolvers.records import Candidate, MentionGroup

__all__ = [
    "DEFAULT_BATCH_SIZE",
    "DEFAULT_MAX_NAMES_PER_GROUP",
    "CandidateLookupError",
    "CandidateSource",
    "LocalCandidateSource",
    "NullCandidateSource",
    "PrefetchedCandidateSource",
    "QidLookupSource",
    "candidate_keys",
    "collect_query_names",
    "escape_sparql",
    "fetch_candidates",
    "fetch_candidates_by_qid",
    "fetch_non_person_kinds",
    "is_unlabelled",
    "person_candidates",
    "query_names",
]

logger = structlog.get_logger()

# A bare item id, which the label service returns in place of a label it could
# not resolve. Never a name, and must never be published as one.
_QID_SHAPE: Final[re.Pattern[str]] = re.compile(r"Q\d+")

_Q_HUMAN: Final[str] = "Q5"
_P_INSTANCE_OF: Final[str] = "P31"
_P_BIRTH: Final[str] = "P569"
_P_DEATH: Final[str] = "P570"

# One query asks for every name in a batch at once. Kept modest because the
# query service times out on large VALUES blocks joined against altLabel.
DEFAULT_BATCH_SIZE: Final[int] = 25

# The query GROUPs rather than joining country, occupation and article
# directly, and that is a performance decision, not a tidiness one. Joined
# plainly, one person yields |countries| x |occupations| x |articles| rows;
# measured on an eight-name batch that was 90 rows and 30 seconds, against 36
# rows and 1.9 seconds aggregated -- the same 35 people either way. At corpus
# scale the difference is between usable and not.

# Which language tags a name is asked about, in preference order.
#
# "mul" is not decoration. Wikidata introduced the multilingual language code
# in 2024 and has been migrating person labels onto it ever since, because a
# name spelled the same in every language does not need one label per
# language. Horatio Nelson (Q83235) has **no en label at all**: his labels are
# en-gb "Horatio Nelson, 1st Viscount Nelson" and mul "Horatio Nelson". An
# en-only literal cannot see him, and handover-log 14.6 mistook that for him
# genuinely lacking the name. Every commander whose label has migrated is
# invisible to an en-only lookup, and the class grows as the migration runs.
#
# The same list drives the label service, so the tags asked about and the tags
# a label can come back in cannot drift apart.
_NAME_LANGUAGE_TAGS: Final[tuple[str, ...]] = ("en", "mul")

# Escaped into a SPARQL string literal; a name carrying a quote or a newline
# would otherwise end the literal early and change the query.
_SPARQL_ESCAPES: Final[tuple[tuple[str, str], ...]] = (
    ("\\", "\\\\"),
    ('"', '\\"'),
    ("\n", "\\n"),
    ("\r", "\\r"),
    ("\t", "\\t"),
)

# ?name is selected, not merely bound. The query matches on label OR altLabel,
# so the requested name often is not the entity's label -- "Duke of
# Wellington" is an alias of "Arthur Wellesley, 1st Duke of Wellington". Ask
# the endpoint which name matched rather than working it out again afterwards
# from the label alone, which silently discarded every alias-matched entity:
# Wellington and Nelson both, until 2026-09-19.
_PERSON_QUERY: Final[str] = """
SELECT ?name ?person ?personLabel ?personDescription ?birth ?birthPrecision
       ?death ?deathPrecision ?sitelinks
       (GROUP_CONCAT(DISTINCT ?countryLabel; separator=", ") AS ?countries)
       (GROUP_CONCAT(DISTINCT ?occupationLabel; separator=", ") AS ?occupations)
       (SAMPLE(?articleUrl) AS ?article) WHERE {{
  VALUES ?name {{ {names} }}
  {match}
  ?person wdt:P31 wd:Q5 .
  OPTIONAL {{ ?person wikibase:sitelinks ?sitelinks . }}
  OPTIONAL {{
    ?person p:P569 ?birthStatement .
    ?birthStatement a wikibase:BestRank ;
                    psv:P569 [ wikibase:timeValue ?birth ;
                             wikibase:timePrecision ?birthPrecision ] .
  }}
  OPTIONAL {{
    ?person p:P570 ?deathStatement .
    ?deathStatement a wikibase:BestRank ;
                    psv:P570 [ wikibase:timeValue ?death ;
                             wikibase:timePrecision ?deathPrecision ] .
  }}
  OPTIONAL {{
    ?person wdt:P27 ?country .
    ?country rdfs:label ?countryLabel .
    FILTER(LANG(?countryLabel) = "en")
  }}
  OPTIONAL {{
    ?person wdt:P106 ?occupation .
    ?occupation rdfs:label ?occupationLabel .
    FILTER(LANG(?occupationLabel) = "en")
  }}
  OPTIONAL {{
    ?articleUrl schema:about ?person ;
                schema:isPartOf <https://en.wikipedia.org/> .
  }}
  SERVICE wikibase:label {{ bd:serviceParam wikibase:language "{languages}" . }}
}}
GROUP BY ?name ?person ?personLabel ?personDescription ?birth ?birthPrecision
         ?death ?deathPrecision ?sitelinks
LIMIT {limit}
"""

# Exact: the entity's label or an alias IS the requested literal.
_MATCH_BY_LABEL: Final[str] = (
    "VALUES ?labelProp { rdfs:label skos:altLabel } ?person ?labelProp ?name ."
)

# Search: the entity is among the top hits for the name. This is the
# fallback for a commander whose Wikidata label is longer than the name an
# infobox writes, which an exact match cannot reach and which the 2026-10
# pilot lost wholesale: Grouchy is "Emmanuel de Grouchy, Marquis de Grouchy",
# Macdonald is "Etienne Jacques Joseph Alexandre Macdonald", Platov is
# "Matvey Ivanovich Platov", Amr ibn al-As is "'Amr ibn al-'As", and
# Schwarzenberg is "Karl Philipp, Prince of Schwarzenberg". The search is
# ranked and wide, so a hit is only a *candidate*: the matcher's fuzzy
# threshold, date gate and margin still decide whether it is linked.
_SEARCH_LIMIT: Final[int] = 8
_MATCH_BY_SEARCH: Final[str] = (
    "SERVICE wikibase:mwapi { "
    'bd:serviceParam wikibase:endpoint "www.wikidata.org" ; '
    'wikibase:api "EntitySearch" ; '
    "mwapi:search ?name ; "
    'mwapi:language "en" ; '
    f'mwapi:limit "{_SEARCH_LIMIT}" . '
    "?person wikibase:apiOutputItem mwapi:item . }"
)

# Items sharing a label or alias with a mention, that are not people. One row
# per name (GROUPed), so a common word cannot flood the result.
_NON_PERSON_QUERY: Final[str] = """
SELECT ?name (GROUP_CONCAT(DISTINCT ?kindLabel; separator="; ") AS ?kinds) WHERE {{
  VALUES ?name {{ {names} }}
  VALUES ?labelProp {{ rdfs:label skos:altLabel }}
  ?item ?labelProp ?name .
  FILTER NOT EXISTS {{ ?item wdt:P31 wd:Q5 }}
  ?item wdt:P31 ?class .
  ?class rdfs:label ?kindLabel .
  FILTER(LANG(?kindLabel) = "en")
}}
GROUP BY ?name
LIMIT {limit}
"""

# The two country/occupation FILTERs above stay English-only on purpose. They
# are tiebreaks that never make a match (matcher._tiebreak_bonus), and they are
# the multi-valued joins whose cross-product cost handover-log 14.2 thirty seconds
# a batch. Widening them would grow the GROUP_CONCAT inputs for no decision
# value. Do not "finish" the mul migration into them.

# Rows, not people: one person yields a row per matched name, and GROUP BY
# groups literals by value *and* language tag, so an entity matching under both
# "X"@en and "X"@mul takes two of these. Truncation is silent at the endpoint
# and would make a batch's candidate set depend on which rows happened to come
# back, against a matcher that breaks ties on Q-id precisely so a re-run orders
# them identically. fetch_candidates warns when a result reaches this.
_QUERY_ROW_LIMIT: Final[int] = 1000


class CandidateLookupError(RuntimeError):
    """Every candidate query failed, so the lookup produced nothing at all.

    Distinct from "these names matched no entity", which is ordinary and
    common. This means the stage never got an answer -- a disallowed path, a
    malformed query, an unreachable endpoint -- and every name would resolve
    as a new entity if the run continued.

    The project's rule is graceful degradation when *part* of a system errors.
    A total failure is not that, and swallowing it is how robots.txt disabled
    every SPARQL query in the project without anyone noticing.
    """


def candidate_keys(candidate: Candidate) -> tuple[str, ...]:
    """Every folded name a candidate can be matched on.

    Args:
        candidate: The entity.

    Returns:
        The folded label followed by the folded aliases, deduplicated and
        with empties dropped.
    """
    keys: list[str] = []
    for value in (candidate.label, *candidate.aliases):
        folded = fold(value)
        if folded and folded not in keys:
            keys.append(folded)
    return tuple(keys)


class CandidateSource(Protocol):
    """Somewhere candidate entities for a mention can be looked up."""

    def prefetch(self, groups: Sequence[MentionGroup]) -> None:
        """Fetch candidates for many groups at once.

        Called before the first :meth:`search`. A source with nothing to
        batch may do nothing.

        Args:
            groups: Every group the run will resolve.
        """
        ...

    def search(self, group: MentionGroup) -> list[Candidate]:
        """Return the entities a group's names could refer to.

        Args:
            group: The mention group to look up.

        Returns:
            Candidates, unordered and ungated. Filtering on lifespan and
            scoring both belong to the matcher.
        """
        ...

    def non_person_kind(self, group: MentionGroup) -> str | None:
        """Say what a group's name is, when Wikidata knows it as a non-person.

        Args:
            group: The mention group to look up.

        Returns:
            A short description such as ``"army group"`` when an item whose
            label or alias is the mention exists and is not a human, otherwise
            None. Only meaningful for a group that found no human candidate.
        """
        ...


@runtime_checkable
class QidLookupSource(Protocol):
    """A candidate source that can also fetch one entity by its Q-id.

    Separate from :class:`CandidateSource` because only manual overrides need
    it: they name the entity outright, so there is no name to search for.
    """

    def candidate_by_qid(self, qid: str) -> Candidate | None:
        """Return the human entity with this Q-id.

        Args:
            qid: An upper-case item id such as ``"Q517"``.

        Returns:
            The entity, or None when the source does not hold it or it is not
            a human with a usable label.
        """
        ...


class NullCandidateSource:
    """A source that knows nothing, for dry runs and deterministic tests."""

    def prefetch(self, groups: Sequence[MentionGroup]) -> None:
        """Do nothing.

        Args:
            groups: Ignored.
        """
        return None

    def search(self, group: MentionGroup) -> list[Candidate]:
        """Return no candidates.

        Args:
            group: Ignored.

        Returns:
            An empty list, so every named group resolves to a new entity.
        """
        return []

    def non_person_kind(self, group: MentionGroup) -> str | None:
        """Know nothing about what a name is.

        Args:
            group: Ignored.

        Returns:
            None.
        """
        return None

    def candidate_by_qid(self, qid: str) -> Candidate | None:
        """Know no entity.

        Args:
            qid: Ignored.

        Returns:
            None.
        """
        return None


def _entities(payload: dict[str, Any]) -> list[dict[str, Any]]:
    """List the entity objects inside a crawled Wikidata payload.

    Args:
        payload: A ``wbgetentities`` response or a bare entity.

    Returns:
        Every entity mapping the payload carries.
    """
    entities = payload.get("entities")
    if isinstance(entities, dict) and entities:
        return [value for value in entities.values() if isinstance(value, dict)]
    return [payload]


def _claim_values(entity: dict[str, Any], prop: str) -> list[dict[str, Any]]:
    """Read the data values of one property's claims.

    Args:
        entity: A Wikidata entity mapping.
        prop: The property id.

    Returns:
        Each claim's ``datavalue.value`` mapping, skipping malformed claims.
    """
    claims = entity.get("claims")
    if not isinstance(claims, dict):
        return []

    values: list[dict[str, Any]] = []
    for claim in claims.get(prop, []) or []:
        if not isinstance(claim, dict):
            continue
        mainsnak = claim.get("mainsnak")
        if not isinstance(mainsnak, dict):
            continue
        datavalue = mainsnak.get("datavalue")
        if not isinstance(datavalue, dict):
            continue
        value = datavalue.get("value")
        if isinstance(value, dict):
            values.append(value)
    return values


def _is_human(entity: dict[str, Any]) -> bool:
    """Whether an entity is an instance of human (Q5).

    Args:
        entity: A Wikidata entity mapping.

    Returns:
        True when any ``P31`` claim names Q5. A battle entity is not a
        candidate commander, and the raw directory holds mostly battles.
    """
    return any(value.get("id") == _Q_HUMAN for value in _claim_values(entity, _P_INSTANCE_OF))


def _claim_year(entity: dict[str, Any], prop: str) -> tuple[int | None, int]:
    """Read a time-valued claim as an astronomical year.

    Args:
        entity: A Wikidata entity mapping.
        prop: A time-valued property id, e.g. ``"P569"``.

    Returns:
        ``(year, slack)``: the astronomical year, or None when the claim is
        absent or coarser than the mapper will convert, and how many years
        either way a coarse (decade or century) value may be off.
    """
    for value in _claim_values(entity, prop):
        literal, _ = wikidata_time_to_date(value)
        year = astronomical_year(literal)
        if year is not None:
            slack = date_slack(value.get("precision"))
            return (year, slack) if slack is not None else (None, 0)
    return None, 0


def _preferred_text(block: Any) -> str:
    """Read a labels or descriptions block in the languages this project reads.

    Tries :data:`_NAME_LANGUAGE_TAGS` in order, then any regional English
    variant. Reading ``en`` alone dropped every ``mul``-only person from the
    local index outright -- not mislabelled, absent -- which would have left
    the offline source blind to exactly the class the SPARQL path was fixed
    for. Nelson is the worked example: his labels are ``en-gb`` and ``mul``.

    Args:
        block: The entity's ``labels`` or ``descriptions`` mapping.

    Returns:
        The first value found, or an empty string.
    """
    if not isinstance(block, dict):
        return ""

    for tag in _NAME_LANGUAGE_TAGS:
        entry = block.get(tag)
        if isinstance(entry, dict) and entry.get("value"):
            return str(entry["value"])

    # A regional variant is a last resort, not a preference: "en-gb" holds
    # Nelson's full styled form where "mul" holds the name people use.
    for tag, entry in sorted(block.items()):
        if str(tag).startswith("en-") and isinstance(entry, dict) and entry.get("value"):
            return str(entry["value"])

    return ""


def person_candidates(
    payload: dict[str, Any], *, include_unlabelled: bool = False
) -> list[Candidate]:
    """Build candidates from one crawled Wikidata payload.

    Args:
        payload: A ``wbgetentities`` response or a bare entity.
        include_unlabelled: Keep a human with no English label, giving it its
            Q-id as the label as the SPARQL path does. Off for name matching,
            where such an entity has nothing to match on.

    Returns:
        One candidate per human entity in the payload. Non-human entities
        yield nothing.

    Note:
        Country and occupation come back as Q-ids in a raw entity dump, not
        as labels, so they are left empty here. They are tiebreaks only, and
        a bare Q-id in a field the LLM prompt renders would be noise.
    """
    candidates: list[Candidate] = []

    for entity in _entities(payload):
        if not _is_human(entity):
            continue

        qid = str(entity.get("id") or "")
        label = _preferred_text(entity.get("labels"))
        if not qid or not (label or include_unlabelled):
            continue
        label = label or qid

        # Aliases from every language asked about, because the bare form a
        # commander is usually called by is as likely to sit under "mul" as
        # under "en", and an alias is the matcher's exact-match key.
        aliases: list[str] = []
        alias_block = entity.get("aliases")
        if isinstance(alias_block, dict):
            for tag in _NAME_LANGUAGE_TAGS:
                for item in alias_block.get(tag, []) or []:
                    if isinstance(item, dict) and item.get("value"):
                        value = str(item["value"])
                        if value not in aliases:
                            aliases.append(value)

        wikipedia_url = ""
        sitelinks = entity.get("sitelinks")
        if isinstance(sitelinks, dict):
            enwiki = sitelinks.get("enwiki")
            if isinstance(enwiki, dict):
                wikipedia_url = str(enwiki.get("url") or "")

        birth_year, birth_slack = _claim_year(entity, _P_BIRTH)
        death_year, death_slack = _claim_year(entity, _P_DEATH)
        candidates.append(
            Candidate(
                qid=qid,
                label=label,
                description=_preferred_text(entity.get("descriptions")),
                aliases=tuple(aliases),
                birth_year=birth_year,
                death_year=death_year,
                birth_slack=birth_slack,
                death_slack=death_slack,
                wikipedia_url=wikipedia_url,
                sitelinks=len(sitelinks) if isinstance(sitelinks, dict) else 0,
            )
        )

    return candidates


class LocalCandidateSource:
    """Candidates indexed from Wikidata entity JSON already on disk.

    Attributes:
        directory: The ``data/raw/wikidata`` directory.
    """

    def __init__(self, directory: Path) -> None:
        """Index every human entity in a directory.

        Args:
            directory: Where the crawl stage wrote entity JSON. A missing
                directory indexes nothing and logs, rather than raising: a
                corpus crawled without person entities is a thin run, not a
                broken one.
        """
        self.directory = directory
        self._by_key: dict[str, list[Candidate]] = {}
        self._by_qid: dict[str, Candidate] = {}
        self._load()

    def _load(self) -> None:
        """Read and index the directory's entity files."""
        if not self.directory.is_dir():
            logger.warning("local_candidates_directory_missing", path=str(self.directory))
            return

        people = 0
        for path in sorted(self.directory.glob("*.json")):
            try:
                payload = json.loads(path.read_text(encoding="utf-8", errors="replace"))
            except (OSError, json.JSONDecodeError) as exc:
                logger.warning("wikidata_entity_unreadable", path=str(path), error=str(exc))
                continue
            if not isinstance(payload, dict):
                continue
            for candidate in person_candidates(payload, include_unlabelled=True):
                self._by_qid.setdefault(candidate.qid.upper(), candidate)
                # An unlabelled entity is reachable by Q-id only, for a manual link.
                if is_unlabelled(candidate):
                    continue
                people += 1
                for key in candidate_keys(candidate):
                    self._by_key.setdefault(key, []).append(candidate)

        logger.info(
            "local_candidates_indexed",
            path=str(self.directory),
            people=people,
            keys=len(self._by_key),
        )

    def prefetch(self, groups: Sequence[MentionGroup]) -> None:
        """Do nothing; the index is built at construction.

        Args:
            groups: Ignored.
        """
        return None

    def search(self, group: MentionGroup) -> list[Candidate]:
        """Look a group's keys up in the index.

        Args:
            group: The mention group.

        Returns:
            Every indexed candidate matching any of the group's keys,
            deduplicated by Q-id.
        """
        found: dict[str, Candidate] = {}
        for key in group.keys:
            for candidate in self._by_key.get(key, []):
                found.setdefault(candidate.qid, candidate)
        return list(found.values())

    def non_person_kind(self, group: MentionGroup) -> str | None:
        """Report nothing; the local index holds only humans.

        Args:
            group: Ignored.

        Returns:
            None.
        """
        return None

    def candidate_by_qid(self, qid: str) -> Candidate | None:
        """Look an entity up by its item id.

        Args:
            qid: An upper-case item id.

        Returns:
            The indexed human entity, or None.
        """
        return self._by_qid.get(qid.upper())


def _escape_sparql(value: str) -> str:
    """Escape a name for use inside a SPARQL string literal.

    Args:
        value: A surface form.

    Returns:
        The name with quotes, backslashes and newlines escaped, so a name
        carrying any of them cannot terminate the literal early and change
        the shape of the query.
    """
    escaped = value
    for char, replacement in _SPARQL_ESCAPES:
        escaped = escaped.replace(char, replacement)
    return escaped


escape_sparql = _escape_sparql


def _sparql_literals(value: str) -> tuple[str, ...]:
    """Render a name as one tagged SPARQL literal per language asked about.

    Args:
        value: A surface form.

    Returns:
        One literal per tag in :data:`_NAME_LANGUAGE_TAGS`, e.g.
        ``('"Horatio Nelson"@en', '"Horatio Nelson"@mul')``. Both are needed:
        Wikidata literals are language-tagged, and a name that has migrated to
        a ``mul`` label does not exist under ``@en`` at all.
    """
    escaped = _escape_sparql(value)
    return tuple(f'"{escaped}"@{tag}' for tag in _NAME_LANGUAGE_TAGS)


# Wikidata time precision codes (Help:Dates). 9 is a whole year; a decade (8)
# and a century (7) are stored as one year somewhere inside the period, and
# editors disagree on which: 1801 or 1850 or 1900 all occur for the 19th
# century, and Decebalus is stored as 100. The stored year is therefore read as
# "within this many years of it", wide enough to cover either convention.
# Millennium (6) and coarser says nothing a lifespan gate can use.
_PRECISION_YEAR: Final[int] = 9
_PRECISION_SLACK_YEARS: Final[dict[int, int]] = {8: 10, 7: 100}


def date_slack(precision: str | int | None) -> int | None:
    """How far a stored Wikidata year may be from the true one.

    Args:
        precision: The time precision code, or None/empty when the source did
            not say (treated as exact, as before precision was fetched).

    Returns:
        0 for a year or finer, 10 for a decade, 100 for a century, or None
        when the date is a millennium or coarser and must be dropped.
    """
    if precision is None or str(precision).strip() == "":
        return 0
    try:
        code = int(str(precision).strip())
    except ValueError:
        return 0
    if code >= _PRECISION_YEAR:
        return 0
    return _PRECISION_SLACK_YEARS.get(code)


def _iso_to_literal(value: str) -> str:
    """Convert a SPARQL xsd:dateTime into the mapper's date literal form.

    Args:
        value: A value such as ``"-0043-03-15T00:00:00Z"`` (44 BC, as XSD
            1.1 counts a year zero), or an empty string when the binding was
            absent.

    Returns:
        A literal :func:`astronomical_year` understands, or an empty string.
        A negative year -Y comes back as the historical ``Y + 1 BC``.
    """
    raw = value.strip()
    if not raw:
        return ""

    # The query service writes an AD year unsigned ("1758-09-29T00:00:00Z")
    # while Wikidata's entity dumps sign it ("+1769-05-01T00:00:00Z"). Accept
    # either: an unhandled "+" makes the year fail isdigit() below, and the
    # candidate then silently loses the lifespan the date gate depends on.
    negative = raw.startswith("-")
    body = raw[1:] if raw[0] in "+-" else raw
    date_part = body.split("T", 1)[0]
    if date_part.count("-") != 2:
        return ""

    year, month, day = date_part.split("-")
    if not year.isdigit():
        return ""

    # The query service zeroes months and days it does not know; the year is
    # the only part the lifespan gate reads, so the rest is made valid.
    month = month if month.isdigit() and month != "00" else "01"
    day = day if day.isdigit() and day != "00" else "01"
    if negative:
        # The query service writes XSD 1.1 years, which have a year zero
        # (1 BC), so "-0043" is 44 BC. Wikidata's entity JSON writes
        # historical years instead and takes a different path.
        return f"{int(year) + 1:04d}-{month}-{day} BC"
    return f"{int(year):04d}-{month}-{day}"


def _looks_like_qid(value: str) -> bool:
    """Whether a string is a bare Wikidata item id rather than a name.

    Args:
        value: A candidate label.

    Returns:
        True for ``"Q83235"`` and the like. The shape is tested rather than
        the value compared against the entity's own id: what matters is that
        it is not a name, not which entity it happens to name.
    """
    return _QID_SHAPE.fullmatch(value.strip()) is not None


def is_unlabelled(candidate: Candidate) -> bool:
    """Whether a candidate has no English label, only the bare Q-id standing in.

    Args:
        candidate: The entity.

    Returns:
        True when the label is a Q-id, as the label service returns for an
        entity with no label in any requested language.
    """
    return _looks_like_qid(candidate.label)


def _preferred_name(label: str, names: set[str], qid: str) -> str:
    """Choose a usable label, given one the label service may have failed on.

    Args:
        label: The label as the endpoint reported it.
        names: The requested names this entity actually matched.
        qid: The entity id, used only as a last resort.

    Returns:
        The reported label when it is a real name. Otherwise the longest name
        the entity matched on -- the fullest form available, tie-broken by
        sort order so a re-run picks the same one -- and failing that the
        Q-id, which is logged because it should be unreachable: every row of
        this query exists because a requested literal matched.
    """
    if not _looks_like_qid(label):
        return label

    usable = sorted(
        (n for n in names if n.strip() and not _looks_like_qid(n)),
        key=lambda n: (-len(n), n),
    )
    if usable:
        logger.warning(
            "sparql_candidate_label_was_a_qid",
            qid=qid,
            used=usable[0],
            matched=sorted(names),
        )
        return usable[0]

    logger.warning("sparql_candidate_label_was_a_qid_with_no_name", qid=qid)
    return qid


def _int_or_zero(value: str) -> int:
    """Read a SPARQL integer binding, treating absence or junk as zero.

    Args:
        value: The flattened binding text.

    Returns:
        The integer, or 0.
    """
    try:
        return int(value)
    except (TypeError, ValueError):
        return 0


def _merge_rows(
    rows: Iterable[dict[str, str]], *, names_are_aliases: bool = True
) -> list[tuple[Candidate, set[str]]]:
    """Fold SPARQL result rows into one candidate per person.

    One person yields a row per country-occupation combination, so the rows
    have to be folded rather than read one to one. Several birth or death
    readings are folded independent of row order, to the widest one: the
    earliest possible birth (year minus slack) and the latest possible death
    (year plus slack), so the prompt and the lifespan gate are stable.

    Args:
        rows: Flattened bindings from :func:`parse_sparql_bindings`.
        names_are_aliases: Whether the requested names that hit an entity are
            recorded as its aliases. True for an exact label or alias lookup,
            where the name genuinely is one of the entity's own. False for a
            ranked search, where the name merely resembles it: recording it as
            an alias would hand the matcher an exact-match key and turn a
            fuzzy hit into a 0.95-confidence link.

    Returns:
        One (candidate, matched names) pair per distinct person, in first-seen
        order. The matched names are the requested strings that actually hit
        this entity's label or one of its aliases, and they are what the
        caller indexes on -- recomputing the match from the label alone loses
        every entity found through ``skos:altLabel``.

        Those names also become the candidate's ``aliases``, which is how the
        matcher gets an exact-match key for a commander whose Wikidata label
        is longer than the name an infobox writes.
    """
    merged: dict[str, dict[str, Any]] = {}

    for row in rows:
        qid = qid_from_uri(row.get("person", ""))
        if qid is None:
            continue
        entry = merged.setdefault(
            qid,
            {
                "label": row.get("personLabel", "") or qid,
                "description": row.get("personDescription", ""),
                "births": [],
                "deaths": [],
                "countries": [],
                "occupations": [],
                "article": row.get("article", ""),
                "sitelinks": _int_or_zero(row.get("sitelinks", "")),
                "names": set(),
            },
        )
        # A person with several best-rank dates yields several rows in an
        # endpoint-chosen order, so the readings are collected and chosen
        # between after the fold rather than first-wins.
        for key, date_field, precision_field in (
            ("births", "birth", "birthPrecision"),
            ("deaths", "death", "deathPrecision"),
        ):
            year = astronomical_year(_iso_to_literal(row.get(date_field, "")))
            slack = date_slack(row.get(precision_field))
            if year is not None and slack is not None:
                entry[key].append((year, slack))
        # GROUP_CONCAT already collapsed these, so a row carries the whole
        # set as one comma-joined string. Its element order is the endpoint's
        # and changes between identical queries, so the fold sorts them below:
        # they are rendered into the LLM prompt, which is hashed for the
        # llm_calls cache. Several rows per person can still
        # arrive when more than one requested name matched them.
        for field, value in (
            ("countries", row.get("countries", "")),
            ("occupations", row.get("occupations", "")),
        ):
            for item in (part.strip() for part in value.split(",")):
                if item and item not in entry[field]:
                    entry[field].append(item)
        matched = row.get("name", "")
        if matched:
            entry["names"].add(matched)

    results: list[tuple[Candidate, set[str]]] = []
    for qid, entry in merged.items():
        names: set[str] = entry["names"]
        # The label service answers with the bare Q-id when it finds no label
        # in the languages asked for. That string must not be mistaken for a
        # name: it becomes a fuzzy matching key, and on a link it is what
        # Decision.canonical_name carries into generals.canonical_name and the
        # primary general_aliases row. A general published as "Q83235" is
        # exactly the kind of silent corruption this project cannot detect
        # downstream. Shape-matched rather than compared to this entity's own
        # id, because the point is that it is not a name.
        label = _preferred_name(str(entry["label"]), names, qid)
        birth = min(entry["births"], key=lambda r: (r[0] - r[1], -r[1], r[0]), default=None)
        death = max(entry["deaths"], key=lambda r: (r[0] + r[1], r[1], r[0]), default=None)
        results.append(
            (
                Candidate(
                    qid=qid,
                    label=label,
                    description=str(entry["description"]),
                    aliases=(
                        tuple(sorted(n for n in names if n != label)) if names_are_aliases else ()
                    ),
                    birth_year=birth[0] if birth else None,
                    death_year=death[0] if death else None,
                    birth_slack=birth[1] if birth else 0,
                    death_slack=death[1] if death else 0,
                    country=", ".join(sorted(entry["countries"])),
                    occupations=tuple(sorted(entry["occupations"])),
                    wikipedia_url=str(entry["article"]),
                    sitelinks=int(entry["sitelinks"]),
                ),
                names,
            )
        )
    return results


DEFAULT_MAX_NAMES_PER_GROUP: Final[int] = 3


def query_names(group: MentionGroup, limit: int = DEFAULT_MAX_NAMES_PER_GROUP) -> list[str]:
    """Choose which of a group's surface forms to ask Wikidata about.

    Args:
        group: The mention group.
        limit: How many forms to keep.

    Returns:
        The display name first, then the other forms, capped. The full set is
        mostly near-duplicates and each one widens the VALUES block.
    """
    unique: list[str] = []
    for name in (group.display_name, *group.surface_forms):
        if name and name not in unique:
            unique.append(name)
    return unique[:limit]


def collect_query_names(
    groups: Sequence[MentionGroup],
    limit: int = DEFAULT_MAX_NAMES_PER_GROUP,
) -> list[str]:
    """Gather every name a run needs to ask about, once each.

    Args:
        groups: Every group the run will resolve.
        limit: Forms per group.

    Returns:
        Distinct names in first-seen order.
    """
    wanted: list[str] = []
    seen: set[str] = set()
    for group in groups:
        for name in query_names(group, limit):
            if name not in seen:
                seen.add(name)
                wanted.append(name)
    return wanted


async def fetch_candidates(
    fetcher: Fetcher,
    names: Sequence[str],
    *,
    batch_size: int = DEFAULT_BATCH_SIZE,
    search: bool = False,
    failed: set[str] | None = None,
) -> dict[str, list[Candidate]]:
    """Ask the query service about many names, in batches.

    One coroutine for the whole run, so the caller opens a single HTTP client
    and a single event loop. A failed batch is logged and skipped: the groups
    it covered then find no candidates and resolve as new entities, which is
    wrong but recoverable on a re-run, and better than aborting a stage that
    has already resolved thousands of mentions.

    Args:
        fetcher: A configured fetcher, supplying rate limiting and retries.
            Handover 5.2 applies here too: the query service is stricter than
            the article API, not laxer.
        names: The surface forms to ask about.
        batch_size: Names per query.
        search: Ask for the entities a ranked name search returns instead of
            those whose label or alias equals the name. The fallback for names
            the exact lookup could not place; see :data:`_MATCH_BY_SEARCH`.
            A search-wide failure degrades to "no extra candidates" rather
            than raising, because the exact lookup has already run.
        failed: Optional output set; the names of every failed batch are added
            to it, so a caller caching answers can tell "matched nothing"
            from "was never answered".

    Returns:
        Each requested name mapped to its candidates. A name that was asked
        about and matched nothing maps to an empty list, which is different
        from a name that was never asked about at all.

    Raises:
        CandidateLookupError: If every batch failed. One failed batch among
            several is a bad query or a blip and degrades quietly; all of
            them failing is a configuration problem, and continuing would
            resolve the whole corpus as new entities.
    """
    by_name: dict[str, list[Candidate]] = {}
    size = max(1, batch_size)

    if not names:
        return by_name

    logger.info(
        "sparql_candidate_prefetch_start",
        names=len(names),
        batches=(len(names) + size - 1) // size,
    )

    batches = 0
    failed_batches = 0
    last_error = ""

    for start in range(0, len(names), size):
        batches += 1
        batch = list(names[start : start + size])
        for name in batch:
            by_name.setdefault(name, [])

        if search:
            literals = [f'"{_escape_sparql(name)}"' for name in batch]
        else:
            literals = [literal for name in batch for literal in _sparql_literals(name)]
        query = _PERSON_QUERY.format(
            names=" ".join(literals),
            match=_MATCH_BY_SEARCH if search else _MATCH_BY_LABEL,
            languages=",".join(_NAME_LANGUAGE_TAGS),
            limit=_QUERY_ROW_LIMIT,
        )
        result = await run_query(fetcher, query)

        if not result.ok or not result.text:
            failed_batches += 1
            if failed is not None:
                failed.update(batch)
            last_error = result.error or f"HTTP {result.status}"
            logger.warning(
                "sparql_candidate_batch_failed",
                names=len(batch),
                status=result.status,
                error=result.error,
            )
            continue

        rows = parse_sparql_bindings(result.text)
        if len(rows) >= _QUERY_ROW_LIMIT:
            # Silent truncation would make the candidate set depend on which
            # rows the endpoint happened to return, which is neither stable
            # across re-runs nor visible in the result.
            logger.warning(
                "sparql_candidate_batch_truncated",
                names=len(batch),
                rows=len(rows),
                limit=_QUERY_ROW_LIMIT,
            )

        candidates = _merge_rows(rows, names_are_aliases=not search)
        indexed = 0
        requested = {fold(name): name for name in batch}
        for candidate, matched_names in candidates:
            # Index on the names the endpoint reported matching. Deriving it
            # from the label instead drops every alias match, which is most
            # of the commanders known by a title.
            targets = {
                requested[folded]
                for folded in (fold(n) for n in matched_names)
                if folded in requested
            }
            if not targets and not search:
                targets = {name for name in batch if fold(name) in set(candidate_keys(candidate))}
            for name in targets:
                by_name[name].append(candidate)
                indexed += 1

        logger.debug(
            "sparql_candidate_batch",
            names=len(batch),
            entities=len(candidates),
            indexed=indexed,
        )

    if batches and failed_batches == batches and search:
        logger.warning("sparql_search_lookup_failed", batches=batches, error=last_error)
    elif batches and failed_batches == batches:
        logger.error(
            "sparql_candidate_lookup_total_failure",
            batches=batches,
            names=len(names),
            error=last_error,
        )
        raise CandidateLookupError(
            f"every one of {batches} candidate queries failed ({last_error}). "
            "Nothing would resolve to a Wikidata entity, so the run is stopping "
            "rather than writing a corpus of new entities."
        )

    matched = sum(1 for found in by_name.values() if found)
    logger.info(
        "sparql_candidate_prefetch_complete",
        names=len(by_name),
        with_candidates=matched,
        failed_batches=failed_batches,
    )
    return by_name


async def fetch_candidates_by_qid(
    fetcher: Fetcher,
    qids: Sequence[str],
    *,
    batch_size: int = DEFAULT_BATCH_SIZE,
    failed: set[str] | None = None,
) -> dict[str, Candidate]:
    """Fetch human entities by item id, for manual overrides.

    The same query and row folding as :func:`fetch_candidates`, with the item
    bound directly instead of matched through a label, so a link an editor
    named outright gets exactly the entity data a searched one would.

    Args:
        fetcher: A configured fetcher, supplying rate limiting and retries.
        qids: Upper-case item ids.
        batch_size: Ids per query.
        failed: Optional output set; the ids of every failed batch are added.

    Returns:
        Each id the endpoint returned a human for. A human with no English
        label comes back with its Q-id as the label (see :func:`is_unlabelled`)
        and the manual override layer names it; this lookup is used only for
        manual links, never for automatic matching. An id that is absent or
        not a human is left out, and the caller reports it rather than
        inventing a person. A failed batch is logged and skipped.
    """
    found: dict[str, Candidate] = {}
    size = max(1, batch_size)
    wanted = list(dict.fromkeys(q.upper() for q in qids))

    for start in range(0, len(wanted), size):
        batch = wanted[start : start + size]
        # ?name is selected by the shared query; an empty literal keeps the
        # template intact and is dropped by _merge_rows as no matched name.
        query = _PERSON_QUERY.format(
            names='""',
            match="VALUES ?person { " + " ".join(f"wd:{q}" for q in batch) + " }",
            languages=",".join(_NAME_LANGUAGE_TAGS),
            limit=_QUERY_ROW_LIMIT,
        )
        result = await run_query(fetcher, query)
        if not result.ok or not result.text:
            logger.warning(
                "sparql_qid_batch_failed", ids=len(batch), status=result.status, error=result.error
            )
            if failed is not None:
                failed.update(batch)
            continue
        for candidate, _ in _merge_rows(
            parse_sparql_bindings(result.text), names_are_aliases=False
        ):
            if _looks_like_qid(candidate.label):
                logger.info("sparql_qid_entity_has_no_label", qid=candidate.qid)
            found[candidate.qid.upper()] = candidate

    logger.info("sparql_qid_prefetch_complete", asked=len(wanted), found=len(found))
    return found


# Wikidata classes that are about the *name*, not about a thing the name denotes.
_NAME_LIKE_CLASS: Final[re.Pattern[str]] = re.compile(
    r"name|nomen|disambiguation|taxon|asteroid|article|deity|demigod|mytholog|fictional",
    re.IGNORECASE,
)


async def fetch_non_person_kinds(
    fetcher: Fetcher,
    names: Sequence[str],
    *,
    batch_size: int = DEFAULT_BATCH_SIZE,
    failed: set[str] | None = None,
) -> dict[str, str]:
    """Find which names are the label or alias of something that is not a human.

    This is the Wikidata half of the non-person filter (instance of something
    other than Q5). "Stavka", "Jena" and "Liechtenstein" are all exact labels
    of items, and none of those items is a man.

    Args:
        fetcher: A configured fetcher, supplying rate limiting and retries.
        names: Surface forms that found no human candidate.
        batch_size: Names per query.
        failed: Optional output set; the names of every failed batch are added.

    Returns:
        Each name that matched a non-human item, mapped to up to three of that
        item's classes ("army group; military formation"). A name matching
        nothing is absent. A failed batch is logged and skipped: the cost of
        missing one is a mention staying a general, which is what happened
        before this filter existed.
    """
    kinds: dict[str, str] = {}
    size = max(1, batch_size)

    for start in range(0, len(names), size):
        batch = list(names[start : start + size])
        query = _NON_PERSON_QUERY.format(
            names=" ".join(literal for name in batch for literal in _sparql_literals(name)),
            limit=_QUERY_ROW_LIMIT,
        )
        result = await run_query(fetcher, query)
        if not result.ok or not result.text:
            logger.warning("sparql_non_person_batch_failed", names=len(batch), error=result.error)
            if failed is not None:
                failed.update(batch)
            continue

        requested = {fold(name): name for name in batch}
        for row in parse_sparql_bindings(result.text):
            name = requested.get(fold(row.get("name", "")))
            if name is None or name in kinds:
                continue
            classes = [part.strip() for part in row.get("kinds", "").split(";") if part.strip()]
            # A name that is also a disambiguation page, a family name, a Roman
            # nomen or a myth is how most real people appear here ("Servilius
            # Geminus", "Alexey Yermolov"), and says nothing against them.
            # Only a class that is not name-like counts as evidence.
            real = sorted({c for c in classes if not _NAME_LIKE_CLASS.search(c)})
            if real:
                kinds[name] = "; ".join(real[:3])

    logger.info("sparql_non_person_complete", names=len(names), non_person=len(kinds))
    return kinds


class PrefetchedCandidateSource:
    """Candidates already fetched, served by name.

    The SPARQL side of the stage is one coroutine (:func:`fetch_candidates`)
    rather than a source that reaches out per group, so the whole run shares
    one HTTP client, one rate limiter and one event loop. What comes back is
    wrapped in this, which is what the rest of the stage sees.
    """

    def __init__(
        self,
        by_name: dict[str, list[Candidate]],
        *,
        max_names_per_group: int = DEFAULT_MAX_NAMES_PER_GROUP,
        non_person: dict[str, str] | None = None,
    ) -> None:
        """Wrap a prefetched mapping as a candidate source.

        Args:
            by_name: Surface form to candidates, from
                :func:`fetch_candidates`.
            max_names_per_group: Must match what the prefetch used, or a
                group's later forms will be looked up under keys that were
                never fetched.
            non_person: Surface form to the class of non-human item it names,
                from :func:`fetch_non_person_kinds`.
        """
        self._by_name = by_name
        self._limit = max(1, max_names_per_group)
        self._non_person = non_person or {}
        self._by_qid: dict[str, Candidate] = {}

    def add_by_qid(self, found: dict[str, Candidate]) -> None:
        """Record entities fetched by item id, from :func:`fetch_candidates_by_qid`.

        Args:
            found: Item id to entity.
        """
        self._by_qid.update({qid.upper(): c for qid, c in found.items()})

    def candidate_by_qid(self, qid: str) -> Candidate | None:
        """Return an entity fetched by item id, or one a name lookup found.

        Args:
            qid: An upper-case item id.

        Returns:
            The entity, or None when neither lookup returned it.
        """
        known = self._by_qid.get(qid.upper())
        if known is not None:
            return known
        for found in self._by_name.values():
            for candidate in found:
                if candidate.qid.upper() == qid.upper():
                    return candidate
        return None

    def extend(self, extra: dict[str, list[Candidate]]) -> None:
        """Add candidates from a second lookup, keeping the first one's order.

        Args:
            extra: Surface form to candidates, e.g. from a ranked search. An
                entity a name already has is not added again.
        """
        for name, found in extra.items():
            present = self._by_name.setdefault(name, [])
            known = {candidate.qid for candidate in present}
            for candidate in found:
                if candidate.qid not in known:
                    present.append(candidate)
                    known.add(candidate.qid)

    def set_non_person(self, kinds: dict[str, str]) -> None:
        """Record which names are the label of a non-human item.

        Args:
            kinds: From :func:`fetch_non_person_kinds`.
        """
        self._non_person.update(kinds)

    def non_person_kind(self, group: MentionGroup) -> str | None:
        """Say what a group's name is when Wikidata knows it as a non-person.

        Args:
            group: The mention group.

        Returns:
            The class of the non-human item a queried name matched, or None.
        """
        for name in query_names(group, self._limit):
            kind = self._non_person.get(name)
            if kind:
                return kind
        return None

    def prefetch(self, groups: Sequence[MentionGroup]) -> None:
        """Do nothing; the fetching already happened.

        Args:
            groups: Ignored.
        """
        return None

    def search(self, group: MentionGroup) -> list[Candidate]:
        """Return the prefetched candidates for a group.

        Args:
            group: The mention group.

        Returns:
            Candidates for any of the group's queried names, deduplicated by
            Q-id.
        """
        found: dict[str, Candidate] = {}
        for name in query_names(group, self._limit):
            for candidate in self._by_name.get(name, []):
                found.setdefault(candidate.qid, candidate)
        return list(found.values())
