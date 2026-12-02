"""
Deterministic parsing of military conflict infoboxes.

The infobox is the best-structured thing on a battle article and the
cheapest to read, so it is parsed first and its values outrank anything an
LLM later reports for the same field.

Wikipedia does not use one template for every engagement. Land battles use
``Infobox military conflict``, but naval, aerial and siege articles reach
for variants that name the same quantity differently: a naval infobox
reports ``ships1`` where a land one reports ``strength1``, and a siege
infobox reports ``garrison``. Those are mapped onto the schema's vocabulary
here, along with the branch each implies, so the merger never has to know
which template a number came from.

Both input forms are handled. The crawl stage stores rendered HTML, whose
infobox is a table of human-readable row labels; a wikitext source, when one
is available, is parsed with mwparserfromhell instead and yields more,
because the template names the variant and the campaignboxes are visible.
Both feed the same field mapping, so everything downstream sees one shape.
"""

from __future__ import annotations

import re
from collections.abc import Mapping, Sequence
from dataclasses import dataclass, field
from typing import Final

import mwparserfromhell
import structlog
from bs4 import BeautifulSoup

from pipeline.extractors.dates import parse_date_text
from pipeline.extractors.derived_sum import (
    GAP_FORMATIONS,
    Component,
    components_of,
    derived_totals,
    lone_survivor,
    record,
)
from pipeline.extractors.infobox_html import find_infobox_table, html_infobox_fields
from pipeline.extractors.links import CommanderLink, commander_wikilinks, titles_in_item
from pipeline.extractors.records import (
    BattleFacts,
    CasualtyReport,
    CommanderMention,
    Provenance,
    SideExtraction,
    SourceExtraction,
    TroopReport,
)
from pipeline.extractors.split import (
    RoutedField,
    SplitPart,
    route_commander_lines,
    route_figure_lines,
    split_raw_lines,
)
from pipeline.extractors.textnorm import (
    MIN_SUMMED_HEADCOUNT,
    Quantity,
    alternative_comparator,
    bracketed_contingent_label,
    classify_figure,
    count_unquantified_formations,
    infer_casualty_type,
    is_equipment_count,
    is_labelled_figure,
    is_non_combatant_figure,
    is_orphan_figure,
    is_personnel_count,
    is_support_arm,
    is_unit_count,
    parse_quantities,
    split_list_items,
    strip_markup,
)

__all__ = [
    "INFOBOX_STRENGTH_DEFAULT_SCOPE",
    "InfoboxVariant",
    "campaign_names",
    "detect_variant",
    "parse_article_infobox",
    "parse_article_infobox_parts",
    "parse_infobox",
    "parse_infobox_html",
    "parse_result",
]

logger = structlog.get_logger()


# The military conflict infobox documents ``strength`` as the forces
# committed to the engagement, so a strength field whose wording says
# nothing else is read as ``engaged``. Wording that does say otherwise still
# wins: see textnorm.resolve_scope. Prose in the article body gets no such
# default, because a sentence carries no field semantics.
INFOBOX_STRENGTH_DEFAULT_SCOPE: Final[str] = "engaged"

# A component below MIN_SUMMED_HEADCOUNT is far likelier a count of guns, ships
# or animals than of men, so it is kept as a report but never summed into a
# derived total.


@dataclass(frozen=True)
class InfoboxVariant:
    """One infobox template family and how its fields map to the schema.

    Attributes:
        name: Short identifier, e.g. ``"naval"``.
        battle_type: The ``battle_type`` enum value the template implies, or
            None when the template does not determine it.
        strength_fields: Field stems that report force size, mapped to the
            ``troop_branch`` they imply. ``None`` means read the branch from
            the wording.
        casualty_fields: Field stems that report losses.
    """

    name: str
    battle_type: str | None
    strength_fields: dict[str, str | None]
    casualty_fields: tuple[str, ...]


_BASE_STRENGTH: Final[dict[str, str | None]] = {
    "strength": None,
    "forces": None,
    "troops": None,
    "units": None,
}

_BASE_CASUALTIES: Final[tuple[str, ...]] = ("casualties", "losses", "casualties and losses")

_VARIANTS: Final[dict[str, InfoboxVariant]] = {
    # "Infobox military conflict" and friends are Wikipedia's universal battle
    # templates: Actium, Trafalgar and Midway all use the plain one. The
    # template name therefore carries no evidence about the domain, so
    # battle_type is left for classify rather than guessed as "field", which
    # would silently label every naval and air battle a land engagement and
    # corrupt the battle_type covariate in agents/model.yaml for exactly the
    # commanders whose ranking depends on it.
    "generic": InfoboxVariant(
        name="generic",
        battle_type=None,
        strength_fields=dict(_BASE_STRENGTH),
        casualty_fields=_BASE_CASUALTIES,
    ),
    "naval": InfoboxVariant(
        name="naval",
        battle_type="naval",
        strength_fields={**_BASE_STRENGTH, "ships": "naval", "vessels": "naval"},
        casualty_fields=(*_BASE_CASUALTIES, "ships lost"),
    ),
    "aerial": InfoboxVariant(
        name="aerial",
        battle_type="aerial",
        strength_fields={**_BASE_STRENGTH, "aircraft": "air", "planes": "air"},
        casualty_fields=(*_BASE_CASUALTIES, "aircraft lost"),
    ),
    "siege": InfoboxVariant(
        # A siege template says a siege happened but not whose side the
        # article is written from, and the schema distinguishes
        # siege_offensive from siege_defensive. Leaving it unset logs a
        # missing field rather than guessing a direction.
        name="siege",
        battle_type=None,
        strength_fields={**_BASE_STRENGTH, "garrison": None, "besiegers": None},
        casualty_fields=_BASE_CASUALTIES,
    ),
    "rendered": InfoboxVariant(
        # Rendered HTML carries row labels, not a template name, so which
        # variant produced it is unknowable. The field names are read
        # generously and battle_type is left for a later stage.
        name="rendered",
        battle_type=None,
        strength_fields={**_BASE_STRENGTH, "ships": "naval", "aircraft": "air", "garrison": None},
        casualty_fields=(*_BASE_CASUALTIES, "ships lost", "aircraft lost"),
    ),
}

_TEMPLATE_VARIANTS: Final[dict[str, str]] = {
    "infobox military conflict": "generic",
    "infobox military operation": "generic",
    "infobox battle": "generic",
    "infobox war": "generic",
    "infobox naval conflict": "naval",
    "infobox naval battle": "naval",
    "infobox naval engagement": "naval",
    "infobox military naval conflict": "naval",
    "infobox air battle": "aerial",
    "infobox aerial engagement": "aerial",
    "infobox military aerial conflict": "aerial",
    "infobox siege": "siege",
    "infobox military siege": "siege",
}

_NAME_FIELDS: Final[tuple[str, ...]] = ("conflict", "battle_name", "name")
_COMBATANT_FIELDS: Final[tuple[str, ...]] = ("combatant", "belligerents", "side")
_COMMANDER_FIELDS: Final[tuple[str, ...]] = ("commander", "commanders", "leader")

# combatant1a / commander2b group sub-allies under a numbered side.
_SIDE_SUFFIX_RE: Final = re.compile(r"^(?P<stem>[a-z_ ]+?)(?P<index>[1-9])(?P<sub>[a-z])?$")

_QUALIFIER_WORDS: Final = "decisive|pyrrhic|marginal|tactical|strategic|minor|major|narrow"
_QUALIFIER_RE: Final = re.compile(rf"\b(?:{_QUALIFIER_WORDS})\b", re.IGNORECASE)
# The victor span may hold qualifiers on either side of the victor's name
# ("Roman pyrrhic victory", "Strategic Soviet victory"); they are split out after.
_RESULT_RE: Final = re.compile(
    r"(?P<who>[A-Za-zÀ-ɏ'’\- ]{2,60}?)\s+victory",
    re.IGNORECASE,
)
# "Victory for Octavian" puts the victor after the word rather than before it.
_VICTORY_FOR_RE: Final = re.compile(
    r"\bvictory\s+for\s+(?:the\s+)?(?P<who>[A-Za-zÀ-ɏ'’\- ]{2,60}?)(?=\s*(?:[,;.\n(]|$))",
    re.IGNORECASE,
)
# Cross-references an editor leaves in a result field: "(see § Aftermath)".
_RESULT_DEBRIS_RE: Final = re.compile(r"\((?:see|cf\.?)\b[^)]*\)", re.IGNORECASE)
_INDECISIVE_RE: Final = re.compile(
    r"\b(?:inconclusive|indecisive|stalemate|draw|status quo ante)\b", re.IGNORECASE
)

_TERRAIN_RE: Final = re.compile(
    r"\b(?:mountain(?:ous)?|hill[sy]?|forest(?:ed)?|wood(?:ed|land)|marsh(?:y|land)?|swamp"
    r"|desert|plain[s]?|river|ford|coastal|open ground|ridge|valley|pass|urban|steppe"
    r"|snow|ice|jungle)\b",
    re.IGNORECASE,
)
_FORTIFIED_RE: Final = re.compile(
    r"\b(?:fort(?:ress|ified|ification)?s?|citadel|redoubt|earthworks?|walls?|bastion"
    r"|entrenchments?|siege works?|stockade)\b",
    re.IGNORECASE,
)


def detect_variant(template_name: str) -> InfoboxVariant | None:
    """Identify which infobox family a template belongs to.

    Args:
        template_name: The raw template name, e.g. ``"Infobox military conflict"``.

    Returns:
        The matching variant, or None if the template is not a conflict infobox.
    """
    key = re.sub(r"\s+", " ", template_name.strip().lower())
    variant_name = _TEMPLATE_VARIANTS.get(key)
    if variant_name is None:
        return None
    return _VARIANTS[variant_name]


def campaign_names(wikitext: str) -> list[str]:
    """List the campaigns a battle's campaignboxes place it in.

    Args:
        wikitext: The full article source.

    Returns:
        Campaign or war names, in template order, without duplicates.
    """
    found: list[str] = []
    for template in mwparserfromhell.parse(wikitext).filter_templates(recursive=True):
        raw = re.sub(r"\s+", " ", str(template.name).strip())
        lowered = raw.lower()
        if not lowered.startswith(("campaignbox", "campaign box")):
            continue
        name = raw.split(" ", 1)[1].strip() if " " in raw else ""
        if not name and template.params:
            name = strip_markup(str(template.params[0].value)).strip()
        if name and name not in found:
            found.append(name)
    return found


# ─── Field collection ────────────────────────────────────────────────────────


def _template_fields(template: mwparserfromhell.nodes.Template) -> dict[str, str]:
    """Read every parameter of an infobox template as cleaned plain text.

    Args:
        template: The infobox template node.

    Returns:
        Normalised field name to cleaned value, blank fields omitted.
    """
    fields: dict[str, str] = {}
    for param in template.params:
        name = re.sub(r"\s+", " ", str(param.name).strip().lower())
        value = strip_markup(str(param.value), infobox=True)
        if name and value:
            fields[name] = value
    return fields


def _indexed_fields(
    fields: dict[str, str], stems: tuple[str, ...]
) -> dict[int, list[tuple[str, str]]]:
    """Collect side-indexed fields, folding sub-lettered variants into their side.

    ``combatant1a`` and ``combatant1b`` name separate allied contingents on
    side 1. They are kept as separate entries so their labels survive, but
    under the same side index, because the battle has two sides regardless of
    how many banners flew on each.

    Args:
        fields: Every infobox field, normalised.
        stems: Field stems to look for, e.g. ``("combatant", "side")``.

    Returns:
        Side index to a list of (field name, value) pairs.
    """
    collected: dict[int, list[tuple[str, str]]] = {}

    for name, value in fields.items():
        match = _SIDE_SUFFIX_RE.match(name)
        if match is None or match.group("stem").strip() not in stems:
            continue
        collected.setdefault(int(match.group("index")), []).append((name, value))

    for entries in collected.values():
        entries.sort(key=lambda pair: pair[0])

    return collected


# ─── Field interpretation ────────────────────────────────────────────────────


def _parse_result(result_text: str) -> tuple[str | None, str | None]:
    """Read a victor and an outcome level out of an infobox result field.

    Args:
        result_text: Cleaned text of the ``result`` field.

    Returns:
        A (victor, outcome_level) pair; either may be None when the field
        does not say.
    """
    if not result_text:
        return None, None

    if _INDECISIVE_RE.search(result_text):
        return None, "indecisive"

    result_text = _RESULT_DEBRIS_RE.sub("", result_text)
    match = _RESULT_RE.search(result_text)
    span = re.sub(r"\s+", " ", match.group("who")).strip(" -–—") if match else ""
    qualifiers = [q.lower() for q in _QUALIFIER_RE.findall(span)]
    who = re.sub(r"\s+", " ", _QUALIFIER_RE.sub(" ", span)).strip(" -–—")

    if not who:
        # "Decisive victory for Octavian": the qualifier filled the span and
        # the victor follows the word "victory".
        victory_for = _VICTORY_FOR_RE.search(result_text)
        if victory_for is None:
            return (None, None) if match is None else (None, _level(qualifiers))
        who = re.sub(r"\s+", " ", victory_for.group("who")).strip(" -–—")
        if match is None:
            return (who or None), "victory"

    return (who or None), _level(qualifiers)


def _level(qualifiers: list[str]) -> str:
    """Map victory qualifiers to an outcome level; decisive and pyrrhic win out."""
    if "decisive" in qualifiers:
        return "decisive_victory"
    if "pyrrhic" in qualifiers:
        return "pyrrhic_victory"
    return "victory"


parse_result = _parse_result


def _is_heading(item: str) -> bool:
    """Say whether a list item is a bold heading line rather than a name.

    Infobox editors put lines such as ``Seventh Coalition:`` inside a
    combatant or commander field to group what follows. The check lives here
    rather than in ``split_list_items`` because that function also feeds the
    LLM passage text, and changing it would re-key the offline LLM cache.

    Args:
        item: One item from :func:`split_list_items`.

    Returns:
        True when the item ends with a colon.
    """
    return item.rstrip().endswith(":")


_MONTH: Final = (
    r"(?:Jan(?:uary)?|Feb(?:ruary)?|Mar(?:ch)?|Apr(?:il)?|May|June?|July?|Aug(?:ust)?"
    r"|Sep(?:t(?:ember)?)?|Oct(?:ober)?|Nov(?:ember)?|Dec(?:ember)?)\.?"
)
_DAY: Final = r"\d{1,2}(?:st|nd|rd|th)?"
_DAY_SPAN: Final = rf"{_DAY}(?:\s*[-–]\s*{_DAY})?"
_DATE: Final = rf"(?:{_DAY_SPAN}\s+{_MONTH}|{_MONTH}\s+{_DAY_SPAN})"
# A date only counts as a prefix at the very start and only with its colon (or
# the "On <date>," form), so a name that merely contains a month is untouched.
_DATE_PREFIX_RE: Final = re.compile(rf"^(?:{_DATE}\s*:|On\s+{_DATE}\s*,)\s*", re.IGNORECASE)
_TRAILING_DATE_RE: Final = re.compile(
    rf"\s+(?:on|from)\s+(?:the\s+)?(?:{_DATE}|{_DAY}|\d{{4}})\s*$", re.IGNORECASE
)
_JOINING_RE: Final = re.compile(
    r",?\s+(?:joined by|and|with|then|later|succeeded by|replaced by)\s+", re.IGNORECASE
)


def _split_compound(item: str, links: Sequence[CommanderLink]) -> list[tuple[str, tuple[str, ...]]]:
    """Turn one commander item into (name, link titles) pairs, one per person.

    An unsplit dated stub such as "X on the 10th, joined by Y and Z on the
    11th" would become one mention named for X alone, and classify would then
    credit X with the whole side under ``rule_single``. So an item that holds
    two or more links to distinct titles and a joining phrase becomes one
    mention per link, each named by its link's display text. Items with zero
    or one link only lose a leading date prefix, so ordinary names never change.

    Args:
        item: One item from :func:`split_list_items`.
        links: The field's wikilinks.

    Returns:
        At least one pair; the name is empty when nothing is left of the item.
    """
    item = _DATE_PREFIX_RE.sub("", item).strip()
    titles = titles_in_item(links, item)
    if len(titles) < 2 or _JOINING_RE.search(item) is None:
        return [(item, titles)]
    display = {title: text for title, text in links}
    return [(_TRAILING_DATE_RE.sub("", display[title]).strip(), (title,)) for title in titles]


def _commander_mentions(
    value: str,
    side_label: str,
    provenance: Provenance,
    first_order: int = 0,
    links: Sequence[CommanderLink] = (),
) -> list[CommanderMention]:
    """Split a commander field into one mention per named person.

    Args:
        value: Cleaned text of a ``commanderN`` field.
        side_label: The side these commanders served.
        provenance: Where the field came from.
        first_order: ``infobox_order`` of the first mention, so a side with
            several commander fields keeps one running order.
        links: The field's wikilinks from the raw wikitext; each mention keeps
            those whose display text is in its own item.

    Returns:
        One mention per item. Roles stay ``unclear``: an infobox lists who
        was present, not who commanded tactically, and deciding that is the
        classify stage's job.
    """
    mentions: list[CommanderMention] = []

    for item in split_list_items(value):
        if _is_heading(item):
            continue
        note_match = re.search(
            r"\((KIA|WIA|POW|MIA|DOW|executed|surrendered)\)", item, re.IGNORECASE
        )
        note = note_match.group(1) if note_match else ""
        for stub, titles in _split_compound(item, links):
            name = re.sub(r"\((?:KIA|WIA|POW|MIA|DOW|executed|surrendered)\)", "", stub, flags=re.I)
            name = name.strip(" 	†*-–—,")
            if not name or name.lower() in ("unknown", "various", "none"):
                continue
            mentions.append(
                CommanderMention(
                    side_label=side_label,
                    name=name,
                    provenance=provenance,
                    apparent_role="unclear",
                    role_evidence=value[:500],
                    note=note.upper() if note else "",
                    infobox_order=first_order + len(mentions),
                    link_titles=titles,
                )
            )

    return mentions


def _classified_branch(
    quantity: Quantity, implied_branch: str | None, *, first_line: bool
) -> tuple[str, bool]:
    """Pick the branch a headcount is stored under.

    A line naming an arm keeps that arm. A line naming a contingent,
    nationality or unit, or a force "under <Name>", is a component, stored as
    ``other`` so reconcile does not read "25,000 Romans" as the Roman side's
    total. Only an explicit total, a figure labelled as a modern estimate, or a
    lone unqualified figure stays ``total``: a labelled modern estimate is the
    anchor reconcile needs to see, not a component to be dropped.

    Args:
        quantity: The parsed figure.
        implied_branch: Branch the field itself implies (``ships1`` is naval).
        first_line: Whether the figure is on the first line of its field.

    Returns:
        The branch, and whether the figure counts equipment rather than men.
    """
    equipment = implied_branch is not None or is_equipment_count(quantity)
    if implied_branch:
        return implied_branch, equipment
    role = classify_figure(quantity, first_in_field=first_line)
    if role == "component":
        return "other", equipment
    return quantity.branch, equipment


def _side_troop_reports(
    fields: list[tuple[str, str]],
    variant: InfoboxVariant,
    side_label: str,
    provenance: Provenance,
) -> list[TroopReport]:
    """Turn a side's strength fields into troop reports.

    Args:
        fields: (field name, value) pairs for this side.
        variant: The infobox family, which decides the branch some fields imply.
        side_label: The side these numbers describe.
        provenance: Where the fields came from.

    Returns:
        One report per number found. Ranges yield two, flagged as bounds.
        Component and arm figures are never stored as ``total``. When a side
        has no total but several components, derived total rows are appended
        (see :mod:`pipeline.extractors.derived_sum`); when it has no total and
        a single component, that figure is promoted to the total.
    """
    reports: list[TroopReport] = []
    equipment: set[int] = set()
    tiny: set[int] = set()
    formations: set[int] = set()
    unsafe: set[int] = set()
    support: set[int] = set()
    non_combatant: dict[int, str] = {}
    comparators: dict[int, float] = {}
    labels: dict[int, str] = {}
    phases: dict[int, tuple[str, str]] = {}
    explicit_totals: set[str] = set()
    has_orphan = False
    unquantified_formations = False

    for field_name, value in fields:
        stem = _SIDE_SUFFIX_RE.match(field_name)
        stem_name = stem.group("stem").strip() if stem else field_name
        if stem_name not in variant.strength_fields:
            continue
        implied_branch = variant.strength_fields[stem_name]

        quantities = parse_quantities(value, default_scope=INFOBOX_STRENGTH_DEFAULT_SCOPE)
        unquantified_formations |= count_unquantified_formations(value) > 0
        first_context = quantities[0].context if quantities else ""
        for position, quantity in enumerate(quantities):
            branch, is_equipment = _classified_branch(
                quantity,
                implied_branch,
                first_line=quantity.block_first or quantity.context == first_context,
            )
            if branch == "total" and not is_equipment:
                if quantity.phase:
                    phases[len(reports)] = (field_name, quantity.phase)
                elif quantity.total_worded:
                    explicit_totals.add(field_name)
            if is_equipment:
                equipment.add(len(reports))
            if is_support_arm(quantity):
                support.add(len(reports))
            # A label before the number may name a phase or a date ("Skirmish:
            # 20,000", "Battle: 40,000"), and a tiny count is more likely guns
            # or animals than men; neither is safe to add into a total. A tiny
            # count whose own words name people is a small detachment.
            small = quantity.value < MIN_SUMMED_HEADCOUNT
            is_unit_figure = small and is_unit_count(quantity)
            is_tiny_count = small and not is_unit_figure and not is_personnel_count(quantity)
            if is_tiny_count:
                tiny.add(len(reports))
            # "2 squadrons" is a count of formations, not men, so it is neither
            # a headcount nor known-harmless: it blocks a closed sum. "5
            # companies (approx. 200 men)" is harmless, its bracket restates it.
            if is_unit_figure:
                (tiny if _is_restated(quantities, position) else formations).add(len(reports))
            # "Spanish (5,000)" names its own contingent, so it is safe to sum
            # where "II Corps: 20,000" is not.
            is_heading_labelled = is_labelled_figure(quantity) and not (
                bracketed_contingent_label(quantity)
            )
            if is_equipment or is_heading_labelled or is_tiny_count or is_unit_figure:
                unsafe.add(len(reports))
            reason = is_non_combatant_figure(quantity, quantities)
            if reason is not None:
                non_combatant[len(reports)] = reason
            if reason == "parenthetical_alternative":
                comparator = alternative_comparator(quantity, quantities)
                if comparator is not None:
                    comparators[len(reports)] = comparator.value
            labels[len(reports)] = _figure_label(quantity)
            has_orphan = has_orphan or is_orphan_figure(quantity)
            reports.append(
                TroopReport(
                    side_label=side_label,
                    reported_value=quantity.value,
                    provenance=provenance,
                    branch=branch,
                    scope=quantity.scope,
                    is_estimate=quantity.is_estimate,
                    is_upper_bound=quantity.is_upper_bound,
                    is_lower_bound=quantity.is_lower_bound,
                    extracted_context=quantity.context,
                    page_or_section=f"infobox:{field_name}",
                )
            )

    _demote_smaller_phase_totals(reports, phases, explicit_totals)

    if reports and not any(r.branch == "total" for r in reports):
        _complete_total(
            reports,
            equipment | tiny,
            unsafe,
            support,
            side_label,
            provenance,
            may_derive=not has_orphan,
            non_combatant=non_combatant,
            labels=labels,
            formations=formations,
            comparators=comparators,
            unquantified_formations=unquantified_formations,
        )

    return reports


def _is_restated(quantities: list[Quantity], position: int) -> bool:
    """Whether a bracketed larger figure on the same line follows this one.

    Args:
        quantities: The field's figures.
        position: Index of the figure being judged.

    Returns:
        True for "5 companies (approx. 200 men)" and "1-2 legions (about
        5,000-10,000 men)": a later bracketed figure restates it.
    """
    here = quantities[position]
    return any(
        after.context == here.context
        and after.line == here.line
        and after.pos > here.pos
        and after.value > here.value
        and bool(re.search(r"\([^)]*$", after.lead))
        for after in quantities
    )


_PHASE_LEAD_ON_RE: Final = re.compile(r"^\W*on\s+", re.IGNORECASE)
_PHASE_DASH_RE: Final = re.compile("\\s*[-\u2010-\u2015\u2212]\\s*")


def _phase_key(phase: str) -> str:
    """Normalise a phase heading so spelling variants of one phase compare equal.

    Args:
        phase: A heading such as "On 1 March 1944" or "16–17 October".

    Returns:
        The heading lowercased, without a leading "on", with one dash
        character and single spaces.
    """
    text = _PHASE_LEAD_ON_RE.sub("", phase.strip())
    text = _PHASE_DASH_RE.sub("-", text)
    return " ".join(text.lower().split())


def _demote_smaller_phase_totals(
    reports: list[TroopReport],
    phases: dict[int, tuple[str, str]],
    explicit_totals: set[str],
) -> None:
    """Keep only the largest phase's side figure as the total, per strength field.

    A field such as Leipzig's gives one side figure per dated phase
    ("16-17 October: 257,000", "18-19 October: 359,000"). They differ only by
    phase, so the largest is the side's total and the others become
    components. A field that also states its own total ("Total: 250,000")
    keeps that figure and every phase figure becomes a component. Their
    ``extracted_context`` keeps the phase heading.

    Args:
        reports: The side's reports, modified in place.
        phases: Index into ``reports`` of each total candidate that sits under
            a phase heading, mapped to its field name and the heading.
        explicit_totals: Names of the fields that state a total of their own.
    """
    by_field: dict[str, dict[str, list[int]]] = {}
    for index, (field_name, phase) in phases.items():
        by_field.setdefault(field_name, {}).setdefault(_phase_key(phase), []).append(index)
    for field_name, by_phase in by_field.items():
        if field_name in explicit_totals:
            winner = None
        elif len(by_phase) < 2:
            continue
        else:
            winner = max(
                by_phase, key=lambda p: max(reports[i].reported_value for i in by_phase[p])
            )
        for phase, indexes in by_phase.items():
            if phase == winner:
                continue
            for index in indexes:
                reports[index].branch = "other"


def _figure_label(quantity: Quantity) -> str:
    """What a figure counts, in lowercase words, to spot a repeated contingent.

    Args:
        quantity: The parsed figure.

    Returns:
        The words after the number, or before it when there are none after.
    """
    # "1 FFF Battalion (350 men)" and "1 LRDG (76 men)" share the noun "men";
    # the name before the bracket is what tells the contingents apart.
    named = bracketed_contingent_label(quantity)
    text = f"{named} {quantity.noun}" if named else (quantity.noun or quantity.lead)
    words = re.findall(r"[a-z]+", text.lower())
    return " ".join(w for w in words if w not in ("the", "of", "and"))


def _complete_total(
    reports: list[TroopReport],
    equipment: set[int],
    unsafe: set[int],
    support: set[int],
    side_label: str,
    provenance: Provenance,
    *,
    may_derive: bool,
    non_combatant: dict[int, str] | None = None,
    labels: dict[int, str] | None = None,
    formations: set[int] | None = None,
    comparators: dict[int, float] | None = None,
    unquantified_formations: bool = False,
) -> None:
    """Give a side without a total either a promoted lone figure or derived totals.

    Args:
        reports: The side's reports, modified in place.
        equipment: Indexes of reports that count equipment, or a few units or
            vessels, not men. They are never promoted to the total.
        unsafe: Indexes of reports that must not be summed.
        support: Indexes of support-arm reports (engineers, sappers, ...).
        side_label: The side the reports describe.
        provenance: Where the figures came from.
        may_derive: False when the field holds bare figures under headings
            the page dropped; their structure is unknown, so no sum is made.
        non_combatant: Index of each figure that counts oarsmen, reserves,
            civilians or a bracketed alternative, mapped to the reason. They
            are left out of every sum and a lone survivor is promoted.
        labels: What each figure counts, to spot a repeated contingent.
        formations: Indexes of small counts of units ("2 squadrons"). They
            are never promoted or summed, and unlike ``equipment`` they block
            a closed sum, since the side may have more men than the rest shows.
            A lone labelled or arm figure left beside them becomes a floor,
            not a total; a bare unlabelled one keeps its point.
        comparators: For each figure excluded as a parenthetical alternative,
            the headcount it was judged an alternative to (for the log).
        unquantified_formations: Whether the field names a formation ("1
            brigade") that no figure measures, which the figure counts skip
            over just as they skip a formation count in ``formations``.
    """
    skipped = equipment | (formations or set())
    excluded = {i: why for i, why in (non_combatant or {}).items() if i not in skipped}
    for index, why in excluded.items():
        logger.info(
            "infobox_non_combatant_excluded",
            side=side_label,
            reason=why,
            value=reports[index].reported_value,
            context=reports[index].extracted_context,
        )
        if why == "parenthetical_alternative":
            logger.info(
                "infobox_parenthetical_alternative_excluded",
                battle=provenance.source_title,
                side=side_label,
                excluded=reports[index].reported_value,
                comparator=(comparators or {}).get(index),
                line=reports[index].extracted_context,
            )
    components = [
        r
        for i, r in enumerate(reports)
        if r.branch == "other" and i not in skipped and i not in excluded
    ]
    arms = [
        r
        for i, r in enumerate(reports)
        if r.branch not in ("other", "total") and i not in skipped and i not in excluded
    ]
    lines = {(r.page_or_section, r.extracted_context) for r in components}
    # "50,000 French troops" on the French side is that side's own figure
    # even though a nationality was named; with nothing else to compare it to,
    # it is the unqualified figure for the side.
    ambiguous = {i for i, why in excluded.items() if why == "reserve_ambiguous"}
    # A bare "reserve" figure may have fought, so the one figure left is not
    # known to be the whole side.
    # A formation count ("2 divisions (~15,000)<br>1 brigade") means the side
    # had more than the one figure shows; promoting a labelled survivor would
    # call that an exact total, so it goes through the floor path instead.
    # Ship counts are the fleet, not a sign that the land force had more men.
    formations_present = unquantified_formations or any(
        reports[i].branch != "naval" for i in (formations or set()) - set(excluded)
    )
    in_components = {id(r) for r in components}
    labelled_survivor = any(
        (labels or {}).get(i) for i, r in enumerate(reports) if id(r) in in_components
    )
    if (
        len(lines) == 1
        and not arms
        and not ambiguous
        and not (formations_present and labelled_survivor)
    ):
        if formations_present:
            record("promotions_with_formations")
        for report in components:
            report.branch = "total"
        return

    if not may_derive:
        return
    figures, gap = components_of(
        reports,
        unsafe,
        support,
        set(excluded),
        labels or {},
        benign=equipment,
        ambiguous=ambiguous,
        formations=formations,
    )
    # A lone arm figure is left to reconcile's lone-branch promotion instead.
    if (
        formations_present
        and len(figures) == 1
        and figures[0].label
        and not figures[0].arm
        and figures[0].low >= MIN_SUMMED_HEADCOUNT
    ):
        gap = gap | {GAP_FORMATIONS}
    if ambiguous and _reserves_dominate(reports, ambiguous, figures):
        # "1,600-2,000 cavalry (reserves)" against 230 other men: a floor of
        # the rest would be far too low and the reserves may well have fought,
        # so the side is left to its own rows.
        record("reserve_dominant_no_derived")
        logger.info(
            "infobox_reserve_dominant_no_derived",
            battle=provenance.source_title,
            side=side_label,
            line=reports[min(ambiguous)].extracted_context,
        )
        return
    survivor = lone_survivor(figures, gap, set(excluded))
    if survivor is not None:
        if survivor.arm:
            # An arm-only figure under-counts the force. Reconcile's lone-branch
            # promotion counts it with the under-count offset; a total here
            # would skip that offset.
            record("arm_survivors_left_to_reconcile")
            return
        record("promotions")
        if formations_present:
            record("promotions_with_formations")
        for report in survivor.reports:
            report.branch = "total"
        return
    reports.extend(derived_totals(figures, gap, side_label, provenance))


def _reserves_dominate(
    reports: list[TroopReport], ambiguous: set[int], figures: list[Component]
) -> bool:
    """Whether the bare "reserve" figures outweigh everything else on the side.

    Args:
        reports: The side's reports.
        ambiguous: Indexes of the bare "reserve" figures set aside.
        figures: The side's remaining components.

    Returns:
        True when the reserves' low figures exceed the sum of the rest.
    """
    reserves = sum(
        reports[i].reported_value
        for i in ambiguous
        if reports[i].is_lower_bound or not reports[i].is_upper_bound
    )
    return reserves > sum(f.low for f in figures)


def _side_casualty_reports(
    fields: list[tuple[str, str]],
    variant: InfoboxVariant,
    side_label: str,
    provenance: Provenance,
) -> list[CasualtyReport]:
    """Turn a side's casualty fields into casualty reports.

    Args:
        fields: (field name, value) pairs for this side.
        variant: The infobox family.
        side_label: The side these losses describe.
        provenance: Where the fields came from.

    Returns:
        One report per number found.
    """
    reports: list[CasualtyReport] = []

    for field_name, value in fields:
        stem = _SIDE_SUFFIX_RE.match(field_name)
        stem_name = stem.group("stem").strip() if stem else field_name
        if stem_name not in variant.casualty_fields:
            continue

        for quantity in parse_quantities(value):
            reports.append(
                CasualtyReport(
                    side_label=side_label,
                    reported_value=quantity.value,
                    provenance=provenance,
                    casualty_type=infer_casualty_type(quantity.context),
                    is_estimate=quantity.is_estimate,
                    extracted_context=quantity.context,
                )
            )

    return reports


def _dedupe_part_of(names: list[str]) -> list[str]:
    """Drop duplicate war and campaign names differing only by a leading article.

    Args:
        names: Names from the ``partof`` field and the campaignboxes.

    Returns:
        The names in order, without duplicates.
    """
    kept: list[str] = []
    seen: set[str] = set()

    for name in names:
        cleaned = re.sub(r"^the\s+", "", name.strip(), flags=re.IGNORECASE)
        key = cleaned.lower()
        if not cleaned or key in seen:
            continue
        seen.add(key)
        kept.append(cleaned)

    return kept


def _build_extraction(
    fields: dict[str, str],
    variant: InfoboxVariant,
    provenance: Provenance,
    *,
    campaigns: list[str],
    fallback_name: str,
    commander_links: Mapping[str, Sequence[CommanderLink]] | None = None,
) -> SourceExtraction:
    """Assemble a source extraction from collected infobox fields.

    Args:
        fields: Normalised field name to value.
        variant: The infobox family.
        provenance: Where the fields came from.
        campaigns: Campaign names from campaignboxes, if any were readable.
        fallback_name: Battle name to use when the infobox names none.
        commander_links: Commander field name to its wikilinks, read from the
            raw wikitext; absent for rendered HTML.

    Returns:
        What the infobox says about the battle.
    """
    place = fields.get("place", "")
    result_text = fields.get("result", "")
    victor, outcome_level = _parse_result(result_text)

    name = next((fields[key] for key in _NAME_FIELDS if fields.get(key)), "")
    part_of = fields.get("partof", "")

    terrain_source = f"{place} {fields.get('territory', '')}"
    date_text = fields.get("date") or None
    parsed_date = parse_date_text(date_text)
    if date_text and parsed_date is None:
        logger.warning("infobox_date_unparseable", date=date_text[:80], battle=fallback_name)
    facts = BattleFacts(
        name=name or fallback_name or None,
        date_start=parsed_date.date_start if parsed_date else None,
        date_end=parsed_date.date_end if parsed_date else None,
        date_precision=parsed_date.precision if parsed_date else None,
        date_circa=parsed_date.circa if parsed_date else None,
        location_name=place or None,
        battle_type=variant.battle_type,
        terrain=sorted({m.group(0).lower() for m in _TERRAIN_RE.finditer(terrain_source)}),
        fortified=True if _FORTIFIED_RE.search(f"{place} {result_text}") else None,
        victor=victor,
        outcome_level=outcome_level,
        outcome_evidence=result_text or None,
        part_of=_dedupe_part_of(([part_of] if part_of else []) + campaigns),
    )

    combatants = _indexed_fields(fields, _COMBATANT_FIELDS)
    commanders = _indexed_fields(fields, _COMMANDER_FIELDS)
    strengths = _indexed_fields(fields, tuple(variant.strength_fields))
    casualties = _indexed_fields(fields, variant.casualty_fields)

    sides: list[SideExtraction] = []
    for index in sorted(set(combatants) | set(commanders) | set(strengths)):
        # A combatant field often holds a coalition as a bulleted list. The
        # first entry names the side; the rest are recorded as aliases so the
        # resolve stage can still match a source that names an ally instead.
        items: list[str] = []
        for _, value in combatants.get(index, []):
            items.extend(split_list_items(value))
        # Headings such as "Seventh Coalition:" group the entries after them
        # and would otherwise become the side's name and polity.
        labels = [item for item in items if not _is_heading(item)]
        if not labels and items:
            labels = [items[0].rstrip().rstrip(":").rstrip()]
        label = labels[0] if labels else f"side {index}"

        side = SideExtraction(
            label=label,
            aliases=labels[1:],
            polity=label if labels else None,
        )
        for field_name, value in commanders.get(index, []):
            side.commanders.extend(
                _commander_mentions(
                    value,
                    label,
                    provenance,
                    len(side.commanders),
                    (commander_links or {}).get(field_name, ()),
                )
            )
        side.troop_reports = _side_troop_reports(
            strengths.get(index, []), variant, label, provenance
        )
        side.casualty_reports = _side_casualty_reports(
            casualties.get(index, []), variant, label, provenance
        )
        sides.append(side)

    notes: list[str] = []
    if variant.battle_type is None:
        notes.append(
            f"{variant.name} infobox does not determine battle_type; left unset for classify"
        )

    logger.debug(
        "infobox_parsed",
        variant=variant.name,
        sides=len(sides),
        troop_reports=sum(len(s.troop_reports) for s in sides),
        source=provenance.source_ref or provenance.source_title,
    )

    return SourceExtraction(
        provenance=provenance,
        facts=facts,
        sides=sides,
        notes=notes,
        unparsed_date_text=date_text if date_text and parsed_date is None else None,
    )


# ─── Entry points ────────────────────────────────────────────────────────────


@dataclass(frozen=True)
class _LocatedInfobox:
    """An infobox found in an article, ready to be built into an extraction.

    Attributes:
        fields: Normalised field name to cleaned text.
        raw_fields: The same fields before markup was stripped. Only the
            wikitext form has anything more raw to offer; for rendered HTML
            this is ``fields`` again.
        variant: The infobox family.
        provenance: Where the fields came from.
        campaigns: Campaign names from campaignboxes.
        commander_links: Commander field name to the article links in its raw
            value. Empty for rendered HTML, whose links are already flattened.
    """

    fields: dict[str, str]
    raw_fields: dict[str, str]
    variant: InfoboxVariant
    provenance: Provenance
    campaigns: list[str]
    commander_links: dict[str, list[CommanderLink]] = field(default_factory=dict)


def _locate_wikitext(wikitext: str, source_ref: str, source_title: str) -> _LocatedInfobox | None:
    found: tuple[mwparserfromhell.nodes.Template, InfoboxVariant] | None = None
    for template in mwparserfromhell.parse(wikitext).filter_templates(recursive=True):
        variant = detect_variant(str(template.name))
        if variant is not None:
            found = (template, variant)
            break

    if found is None:
        logger.info("no_conflict_infobox_found", source=source_ref or source_title)
        return None

    template, variant = found
    raw_fields = {
        re.sub(r"\s+", " ", str(param.name).strip().lower()): str(param.value)
        for param in template.params
    }
    return _LocatedInfobox(
        fields=_template_fields(template),
        raw_fields=raw_fields,
        variant=variant,
        provenance=Provenance(
            source_type="wikipedia_infobox",
            extraction_method="infobox_parser",
            source_ref=source_ref,
            source_title=source_title,
        ),
        campaigns=campaign_names(wikitext),
        commander_links={
            name: links
            for name, raw in raw_fields.items()
            if _field_role(name, variant) == "commander"
            if (links := commander_wikilinks(raw))
        },
    )


def _locate_html(html: str, source_ref: str, source_title: str) -> _LocatedInfobox | None:
    table = find_infobox_table(BeautifulSoup(html, "html.parser"))
    if table is None:
        logger.info("no_rendered_infobox_found", source=source_ref or source_title)
        return None

    fields = html_infobox_fields(table)

    if not fields:
        logger.info("rendered_infobox_had_no_readable_rows", source=source_ref)
        return None

    return _LocatedInfobox(
        fields=fields,
        raw_fields=fields,
        variant=_VARIANTS["rendered"],
        provenance=Provenance(
            source_type="wikipedia_infobox",
            extraction_method="infobox_parser",
            source_ref=source_ref,
            source_title=source_title,
        ),
        campaigns=[],
    )


def _build_located(located: _LocatedInfobox, fallback_name: str) -> SourceExtraction:
    return _build_extraction(
        located.fields,
        located.variant,
        located.provenance,
        campaigns=located.campaigns,
        fallback_name=fallback_name,
        commander_links=located.commander_links,
    )


def parse_infobox(
    wikitext: str,
    *,
    source_ref: str = "",
    source_title: str = "",
) -> SourceExtraction | None:
    """Parse a battle article's conflict infobox from MediaWiki source.

    Args:
        wikitext: The full MediaWiki source of a battle article.
        source_ref: URL or file path identifying the article.
        source_title: Human-readable article title.

    Returns:
        What the infobox says, or None when the article has no conflict
        infobox. A None return is a fact about the article, not an error:
        the caller logs it as a missing source and carries on with the body
        and Wikidata passes.
    """
    located = _locate_wikitext(wikitext, source_ref, source_title)
    return None if located is None else _build_located(located, source_title)


def parse_infobox_html(
    html: str,
    *,
    source_ref: str = "",
    source_title: str = "",
) -> SourceExtraction | None:
    """Parse a battle article's conflict infobox from rendered HTML.

    This is what the crawl stage actually stores. A rendered infobox gives
    the same quantities as the template but names them with human labels and
    does not say which template variant produced it, so ``battle_type`` is
    left for a later stage rather than guessed.

    Args:
        html: The article's rendered HTML.
        source_ref: URL or file path identifying the article.
        source_title: Human-readable article title.

    Returns:
        What the infobox says, or None when the page has no infobox table.
    """
    located = _locate_html(html, source_ref, source_title)
    return None if located is None else _build_located(located, source_title)


def parse_article_infobox(
    raw: str,
    *,
    is_html: bool,
    source_ref: str = "",
    source_title: str = "",
) -> SourceExtraction | None:
    """Parse an article's infobox from whichever form the crawl stored.

    Args:
        raw: The article source.
        is_html: True for rendered HTML, False for MediaWiki source.
        source_ref: URL or file path identifying the article.
        source_title: Human-readable article title.

    Returns:
        What the infobox says, or None when the article has none.
    """
    if is_html:
        return parse_infobox_html(raw, source_ref=source_ref, source_title=source_title)
    return parse_infobox(raw, source_ref=source_ref, source_title=source_title)


# ─── Split articles ──────────────────────────────────────────────────────────


def _field_role(name: str, variant: InfoboxVariant) -> str | None:
    """Say whether a field lists commanders, strengths or casualties."""
    match = _SIDE_SUFFIX_RE.match(name)
    stem = match.group("stem").strip() if match else name
    if stem in _COMMANDER_FIELDS:
        return "commander"
    if stem in variant.strength_fields or stem in variant.casualty_fields:
        return "figure"
    return None


def _route_fields(
    located: _LocatedInfobox, parts: Sequence[SplitPart], source: str
) -> dict[str, RoutedField]:
    """Route every commander, strength and casualty field to the parts."""
    routed: dict[str, RoutedField] = {}
    for name, raw in located.raw_fields.items():
        role = _field_role(name, located.variant)
        if role is None or name not in located.fields:
            continue
        lines = split_raw_lines(raw)
        field_routing = (
            route_commander_lines(lines, parts)
            if role == "commander"
            else route_figure_lines(lines, parts)
        )
        routed[name] = field_routing
        for line in field_routing.unrouted:
            logger.info(
                "infobox_split_line_unrouted",
                source=source,
                field=name,
                line=line[:120],
                reason=(
                    "commander line before any part heading"
                    if role == "commander"
                    else "figure names no part and is not nested under one that does; "
                    "it describes the whole battle"
                ),
            )
    return routed


def _build_parts(
    located: _LocatedInfobox, parts: Sequence[SplitPart], source: str
) -> dict[str, SourceExtraction]:
    routed = _route_fields(located, parts, source)
    built: dict[str, SourceExtraction] = {}
    for part in parts:
        part_fields = dict(located.fields)
        for name, field_routing in routed.items():
            lines = field_routing.by_part[part.key]
            if lines:
                part_fields[name] = "\n".join(lines)
            else:
                del part_fields[name]
        extraction = _build_extraction(
            part_fields,
            located.variant,
            located.provenance,
            campaigns=located.campaigns,
            fallback_name=part.name,
            commander_links=located.commander_links,
        )
        extraction.facts.name = part.name
        built[part.key] = extraction
    return built


def parse_article_infobox_parts(
    raw: str,
    *,
    is_html: bool,
    parts: Sequence[SplitPart],
    source_ref: str = "",
    source_title: str = "",
) -> dict[str, SourceExtraction] | None:
    """Parse an article's infobox once per part of a split article.

    Each part gets both sides with the article's side labels, the article-level
    facts (date, place, result) and only the commander, strength and casualty
    lines that :mod:`pipeline.extractors.split` routes to it. Lines that name
    no part are logged and written to none.

    Args:
        raw: The article source.
        is_html: True for rendered HTML, False for MediaWiki source.
        parts: The battles the article is split into.
        source_ref: URL or file path identifying the article.
        source_title: Human-readable article title.

    Returns:
        Part key to what the infobox says about that part, or None when the
        article has no infobox.
    """
    located = (
        _locate_html(raw, source_ref, source_title)
        if is_html
        else _locate_wikitext(raw, source_ref, source_title)
    )
    if located is None:
        return None
    return _build_parts(located, parts, source_ref or source_title)
