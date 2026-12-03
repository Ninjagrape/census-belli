"""Derived side totals for infoboxes that list components but no total.

A side whose strength field names arms or contingents ("30,000 infantry",
"2,000 cavalry") and never a total gets one derived figure so reconcile has
something to read. What that figure means depends on whether the list is
closed (the infobox names every part exactly once) or partial:

=========================  ================================================
Case                       Output
=========================  ================================================
closed, all points         one point ``total`` (the sum)
closed, some ranges        a lower and an upper bound row sharing one
                           context, which reconcile merges into one range
partial                    a lower-bound floor
=========================  ================================================

A list is partial when both partitions (arms and contingents) are present, an
arm or a contingent label repeats, a component is itself open ended ("over",
"+", "up to"). A repeated arm or label contributes its largest figure once,
with two exceptions that sum instead (the side stays a partial floor):

* Qualified repeats. A component's qualifier is the words directly before
  its arm noun ("numidian", "gallic germanic"; see :func:`qualifier_of`);
  words after the noun never qualify. Repeats of one arm sum when every
  repeat has a qualifier and no two qualifiers (compared as stems) are equal
  or nested ("9,600 Numidian cavalry" + "1,600 Gallic and Germanic
  cavalry"). "Cavalry according to Livy" vs "Polybius", "initially" vs
  "later" and "allied" vs "Roman and allied" stay alternatives.
* Cross-partition. When every component on the side has a qualifier, no two
  of one arm have equal or nested qualifiers, and no contingent without an
  arm noun ("40,000 Carthaginians") shares a qualifier stem with an arm
  component ("Carthaginian cavalry"), arms and contingents are summed
  together instead of keeping the larger partition (Wandiwash: European
  infantry, Indian sepoys, European cavalry, Indian cavalry).

Every derived row's context starts with ``derived:`` and carries its
component contexts, so a reviewer can see what was summed and so the
plausibility filters judge it by the components' wording.
"""

from __future__ import annotations

import re
from collections import Counter
from dataclasses import dataclass, replace
from typing import Final

import structlog

from pipeline.extractors.records import Provenance, TroopReport
from pipeline.extractors.textnorm import (
    _ARM_NOUN_RE,
    _PERSONNEL_NOUN_RE,
    MIN_SUMMED_HEADCOUNT,
)

__all__ = [
    "DERIVED_ORIGIN",
    "components_of",
    "derived_totals",
    "log_tally",
    "lone_survivor",
    "qualifier_of",
    "record",
    "reset_tally",
]

logger = structlog.get_logger()

# Why a side's component list cannot be called closed even though every figure
# that was read adds up: a "no more than" figure was passed over, a figure was
# skipped as unsafe to sum (a labelled or phase figure may be part of the side),
# or a bare "reserve" figure may have fought.
GAP_CEILING: Final[str] = "ceiling"
GAP_UNSAFE: Final[str] = "unsafe"
GAP_RESERVE: Final[str] = "reserve"
# A small count of units ("2 divisions", "1 brigade") was passed over: the side
# had more men than the figures read show, even when only one figure is left.
GAP_FORMATIONS: Final[str] = "formations"
_FLOOR_EVENTS: Final[dict[str, str]] = {
    GAP_FORMATIONS: "floors_from_formations",
    GAP_CEILING: "floors_from_ceiling",
    GAP_UNSAFE: "floors_from_unsafe_skip",
    GAP_RESERVE: "floors_from_reserve",
}

# Counts of what the derived-sum rule did, read from the extract log so a refit
# can check them. Extract runs single-threaded, one battle at a time.
_TALLY: Counter[str] = Counter()


def record(event: str) -> None:
    """Count one derived-sum outcome (``closed_points``, ``promotions``, ...)."""
    _TALLY[event] += 1


def reset_tally() -> None:
    """Zero the counts at the start of an extract run."""
    _TALLY.clear()


def log_tally() -> None:
    """Log the run's derived-sum counts as one ``extract_derived_sum_summary`` event."""
    keys = (
        "closed_points",
        "closed_range_pairs",
        "partial_floors",
        "promotions",
        "promotions_with_formations",
        "arm_survivors_left_to_reconcile",
        "arm_repeat_floors",
        "qualified_repeat_sums",
        "cross_partition_sums",
        "reserve_dominant_no_derived",
        "floors_from_reserve",
        "floors_from_unsafe_skip",
        "floors_from_formations",
        "floors_from_ceiling",
    )
    logger.info("extract_derived_sum_summary", **{key: _TALLY[key] for key in keys})


DERIVED_ORIGIN: Final[str] = "infobox:derived_total"

# A component that is itself a floor: "over 5,000", "at least", "30,000+".
_OPEN_WORDING_RE: Final = re.compile(
    r"\d\s*\+|\bover\b|\bat least\b|\bmore than\b|\bin excess of\b", re.IGNORECASE
)
_MODERN: Final[str] = "modern_scholarly"
_UNLABELLED: Final[str] = "unlabelled"


@dataclass(frozen=True)
class Component:
    """One whole figure of a side: a point, a range pair or an open figure.

    Attributes:
        reports: The troop report (or the lower and upper rows of a range).
        arm: The arm of service, or "" for a contingent.
        label: What the figure counts, lowercased; "" when it names nothing.
        low: The figure, or a range's low end.
        high: The figure, or a range's high end.
        is_range: Whether the figure was written as a range.
        is_open: Whether the wording says the figure is a floor or a ceiling,
            so a sum containing it cannot be a complete count.
    """

    reports: tuple[TroopReport, ...]
    arm: str
    label: str
    low: float
    high: float
    is_range: bool
    is_open: bool


def _is_range_pair(first: TroopReport, second: TroopReport) -> bool:
    """Whether two adjacent rows are the lower and upper end of one range."""
    return (
        first.is_lower_bound
        and not first.is_upper_bound
        and second.is_upper_bound
        and not second.is_lower_bound
        and first.extracted_context == second.extracted_context
        and first.page_or_section == second.page_or_section
        and first.branch == second.branch
    )


def components_of(
    reports: list[TroopReport],
    unsafe: set[int],
    support: set[int],
    excluded: set[int],
    labels: dict[int, str],
    benign: set[int] | None = None,
    ambiguous: set[int] | None = None,
    formations: set[int] | None = None,
) -> tuple[list[Component], frozenset[str]]:
    """Group a side's rows into whole figures, leaving out what must not be summed.

    Args:
        reports: The side's reports, none of which is a total.
        unsafe: Indexes that must not be summed (equipment, labelled figures,
            tiny counts).
        support: Indexes of support-arm figures stored as ``other``, which
            count as an arm of their own.
        excluded: Indexes of non-combatant figures (see
            :func:`pipeline.extractors.textnorm.is_non_combatant_figure`).
        labels: What each index's figure counts, for repeated-label checks.
        benign: Indexes in ``unsafe`` that are known not to be men (equipment,
            tiny counts); skipping them says nothing about the list.
        ambiguous: Indexes in ``excluded`` that may have fought (a bare
            "reserve" figure); leaving them out makes any sum a floor.
        formations: Indexes in ``unsafe`` that count formations ("2
            squadrons"); skipping one is the ``formations`` gap.

    Returns:
        The components in source order, and the reasons the list is not
        closed: ``ceiling`` (a lone "up to" figure was passed over),
        ``unsafe`` (a labelled or phase figure that may be part of the side was
        skipped) and ``reserve`` (see ``ambiguous``). Empty when nothing is
        missing; any reason makes a sum a floor and blocks promotion.
    """
    reasons: set[str] = set()
    if ambiguous and ambiguous & excluded:
        reasons.add(GAP_RESERVE)
    paired: dict[int, int] = {
        i: i + 1 for i in range(len(reports) - 1) if _is_range_pair(reports[i], reports[i + 1])
    }
    skip: set[int] = set(paired.values())
    components: list[Component] = []
    for index, report in enumerate(reports):
        if index in skip or report.branch == "total":
            continue
        if index in excluded:
            continue
        if index in unsafe:
            if index in (formations or set()):
                reasons.add(GAP_FORMATIONS)
            elif index not in (benign or set()):
                reasons.add(GAP_UNSAFE)
            continue
        arm = "engineers" if index in support and report.branch == "other" else report.branch
        arm = "" if arm == "other" else arm
        group: tuple[TroopReport, ...] = (report,)
        low = high = report.reported_value
        is_range = index in paired
        if is_range:
            upper = reports[paired[index]]
            group = (report, upper)
            high = upper.reported_value
        elif report.is_upper_bound and not report.is_lower_bound:
            reasons.add(GAP_CEILING)
            continue
        is_open = (not is_range and report.is_lower_bound) or bool(
            _OPEN_WORDING_RE.search(report.extracted_context)
        )
        components.append(
            Component(
                reports=group,
                arm=arm,
                label=labels.get(index, ""),
                low=low,
                high=high,
                is_range=is_range,
                is_open=is_open,
            )
        )
    return components, frozenset(reasons)


def lone_survivor(
    components: list[Component], gap: frozenset[str], excluded: set[int]
) -> Component | None:
    """The single component left once non-combatant figures are set aside.

    Args:
        components: The side's components.
        gap: The reasons the list is not closed (see :func:`components_of`).
        excluded: Indexes of excluded non-combatant figures.

    Returns:
        The component to promote to the side's total, or None unless exactly
        one remains and at least one figure was excluded as a non-combatant.
    """
    if excluded and len(components) == 1 and not gap:
        return components[0]
    return None


# Label words that never tell two contingents apart. Arm and personnel nouns
# come from textnorm's regexes; this closed list adds unit types, generic
# words, estimate and range wording, and dates. Anything else left in a label
# counts as a qualifier, so an unfamiliar noun ("garrison") is one; repeats of
# it share the word and still collapse.
_UNIT_WORDS: Final[frozenset[str]] = frozenset(
    [
        "line",
        "light",
        "heavy",
        "regular",
        "regulars",
        "grenadier",
        "grenadiers",
        "dragoon",
        "dragoons",
        "hussar",
        "hussars",
        "legionaries",
        "foot",
        "horse",
        "mounted",
        "militia",
        "artillery",
        "guns",
        "gun",
        "field",
        "native",
    ]
)
_GENERIC_WORDS: Final[frozenset[str]] = frozenset(
    [
        "men",
        "troops",
        "troop",
        "soldiers",
        "soldier",
        "forces",
        "force",
        "army",
        "combatants",
        "personnel",
        "strength",
        "total",
        "fighting",
        "available",
        "effective",
        "approx",
        "approximately",
        "about",
        "around",
        "circa",
        "c",
        "ca",
        "nearly",
        "roughly",
        "some",
        "estimated",
        "estimate",
        "estimates",
        "modern",
        "scholarly",
        "claimed",
        "per",
        "each",
        "to",
        "or",
        "between",
        "from",
        "up",
        "over",
        "least",
        "more",
        "than",
        "at",
        "in",
        "on",
        "by",
        "with",
        "excess",
        "possibly",
        "perhaps",
        "maybe",
    ]
)
_DATE_WORDS: Final[frozenset[str]] = frozenset(
    [
        "jan",
        "january",
        "feb",
        "february",
        "mar",
        "march",
        "apr",
        "april",
        "may",
        "jun",
        "june",
        "jul",
        "july",
        "aug",
        "august",
        "sep",
        "sept",
        "september",
        "oct",
        "october",
        "nov",
        "november",
        "dec",
        "december",
        "day",
        "days",
        "st",
        "nd",
        "rd",
        "th",
        "bc",
        "bce",
        "ad",
        "ce",
    ]
)
_NON_QUALIFIER_WORDS: Final[frozenset[str]] = _UNIT_WORDS | _GENERIC_WORDS | _DATE_WORDS


def _is_noun(word: str) -> bool:
    """Whether a label word is an arm or personnel noun."""
    return bool(_ARM_NOUN_RE.match(word) or _PERSONNEL_NOUN_RE.match(word))


def qualifier_of(label: str) -> str:
    """The ethnic, national or contingent words that name a figure's people.

    The qualifier is the words directly before the arm or personnel noun
    ("numidian" in "numidian cavalry", "gallic germanic" in "gallic germanic
    cavalry"), minus the stop-lists above. Words after the noun never
    qualify: "cavalry according to livy", "cavalry at zama" and "cavalry
    initially" are the same people described twice. A label with no noun
    ("iberians", "allies") is a contingent, and its qualifier is all its
    words minus the stop-lists.

    Args:
        label: The lowercased label (see ``infobox._figure_label``).

    Returns:
        The qualifier words joined by spaces; "" when nothing is left, which
        means the figure is unqualified ("infantry", "line infantry").
    """
    words = label.split()
    noun_at = next((i for i, w in enumerate(words) if _is_noun(w)), None)
    named = words if noun_at is None else words[:noun_at]
    return " ".join(w for w in named if w not in _NON_QUALIFIER_WORDS)


def _stem(word: str) -> str:
    """Fold plural and adjective forms: "carthaginians" -> "carthaginian".

    Strips a trailing "ies"/"ied" to "y" ("allies", "allied" -> "ally") and
    otherwise one trailing "s" ("romans" -> "roman"). Deliberately crude:
    "Romans" and "Latin" stay distinct, which only costs a missed sum.
    """
    if len(word) > 4 and word.endswith(("ies", "ied")):
        return word[:-3] + "y"
    if len(word) > 3 and word.endswith("s") and not word.endswith("ss"):
        return word[:-1]
    return word


def qualifier_stems(label: str) -> frozenset[str]:
    """The stemmed words of a label's qualifier (see :func:`qualifier_of`)."""
    return frozenset(_stem(w) for w in qualifier_of(label).split())


def _group_key(component: Component, ordinal: int) -> tuple[str, str]:
    """Key under which repeated arms or contingent labels collapse to one figure."""
    if component.arm:
        return ("arm", component.arm)
    if component.label:
        return ("label", component.label)
    return ("single", str(ordinal))


def _nested_or_equal(first: frozenset[str], second: frozenset[str]) -> bool:
    """Whether one qualifier's stems contain the other's ("allied" in "roman allied")."""
    return first <= second or second <= first


def _distinct_qualifiers(members: list[Component]) -> bool:
    """Whether repeats name different peoples: all qualified, none equal or nested, no range."""
    if any(c.is_range for c in members):
        return False
    stems = [qualifier_stems(c.label) for c in members]
    if not all(stems):
        return False
    return not any(
        _nested_or_equal(stems[i], stems[j])
        for i in range(len(stems))
        for j in range(i + 1, len(stems))
    )


def _fully_qualified(components: list[Component]) -> bool:
    """Whether arms and contingents may be summed together.

    True when every component has a qualifier, none is a range, no two of one
    arm (or two contingents) have equal or nested qualifiers, and no
    contingent whose label names no arm shares a qualifier word with an arm
    component ("40,000 Carthaginians" already contains "4,000 Carthaginian
    cavalry").
    """
    if len(components) < 2 or any(c.is_range for c in components):
        return False
    stems = [qualifier_stems(c.label) for c in components]
    if not all(stems):
        return False
    for i, first in enumerate(components):
        for j in range(i + 1, len(components)):
            second = components[j]
            if first.arm == second.arm and _nested_or_equal(stems[i], stems[j]):
                return False
            if bool(first.arm) != bool(second.arm):
                contingent, arm_stems = (first, stems[j]) if not first.arm else (second, stems[i])
                own = stems[i] if not first.arm else stems[j]
                has_noun = any(_is_noun(w) for w in contingent.label.split())
                if not has_noun and own & arm_stems:
                    return False
    return True


def _collapse_repeats(parts: list[Component]) -> tuple[list[Component], set[str], bool]:
    """Keep the largest figure per arm or label, unless repeats name distinct peoples.

    Args:
        parts: One partition's components.

    Returns:
        The kept components; the kinds of key that repeated and were cut to
        their largest figure (``arm``, ``label`` or both; empty when none
        was); and whether a group of repeats was summed because every repeat
        had its own qualifier.
    """
    groups: dict[tuple[str, str], list[Component]] = {}
    for ordinal, component in enumerate(parts):
        groups.setdefault(_group_key(component, ordinal), []).append(component)
    kept: list[Component] = []
    repeated: set[str] = set()
    summed = False
    for key, members in groups.items():
        if len(members) == 1:
            kept.append(members[0])
        elif key[0] == "arm" and _distinct_qualifiers(members):
            kept.extend(members)
            summed = True
        else:
            repeated.add(key[0])
            kept.append(max(members, key=lambda c: (c.low, c.high)))
    return kept, repeated, summed


def _component_regimes(kept: list[Component]) -> str:
    """The regime a derived sum may carry, given its components'.

    Modern only when every component is modern, so one "(modern estimate)"
    figure cannot turn a sum of unlabelled figures into a zero-bias anchor.

    Args:
        kept: The components that were summed.

    Returns:
        ``modern_scholarly`` if all are, else their common regime, else
        ``unlabelled``.
    """
    # Imported here: reconcile imports the extractors, not the reverse, and
    # the regime parser is the one place that knows what a marker means.
    from pipeline.reconcilers.claims import classify_regime

    regimes = {
        classify_regime(c.reports[0].extracted_context, value=c.reports[0].reported_value)
        for c in kept
    }
    if len(regimes) == 1:
        return regimes.pop()
    return _UNLABELLED


def _describe(component: Component, *, with_label: bool) -> str:
    """A component as plain text carrying its figure and no source markers."""
    figure = (
        f"{component.low:,.0f}-{component.high:,.0f}"
        if component.is_range
        else f"{component.low:,.0f}"
    )
    name = component.arm or component.label
    return f"{figure} {name}".strip() if with_label else figure


def _context(kept: list[Component], head: str, values: list[float]) -> str:
    """Build the context so that the regime parser reads the intended regime.

    The components' own contexts are used when the regime parser, reading them
    joined, gives the regime the components agree on. When they disagree about
    markers the joined text would answer "modern" or an ancient claim for the
    whole sum, so the markers are dropped and only the figures are kept.

    Args:
        kept: The components that were summed.
        head: The ``derived: ...`` prefix.
        values: The values of the rows that will carry the context.

    Returns:
        The context string.
    """
    from pipeline.reconcilers.claims import classify_regime

    target = _component_regimes(kept)
    contexts = list(dict.fromkeys(r.extracted_context for c in kept for r in c.reports))
    candidates = [
        head + "; ".join(contexts),
        head + "; ".join(_describe(c, with_label=True) for c in kept),
        head + "; ".join(_describe(c, with_label=False) for c in kept),
    ]
    for text in candidates:
        if all(classify_regime(text, value=v) == target for v in values):
            return text
    # Nothing reads as the target; plain figures read as unlabelled, the
    # conservative answer, and that is the last candidate.
    return candidates[-1]


def derived_totals(
    components: list[Component],
    gap: frozenset[str],
    side_label: str,
    provenance: Provenance,
) -> list[TroopReport]:
    """Turn a side's components into its derived total rows.

    Args:
        components: The side's components (see :func:`components_of`).
        gap: The reasons the list is not closed (see :func:`components_of`).
        side_label: The side the sum describes.
        provenance: Where the figures came from.

    Returns:
        A point row for a closed list of points, a lower-bound and an
        upper-bound row sharing one context for a closed list with ranges,
        a lower-bound floor for a partial list (also for the one figure that
        repeats collapsed into), or no rows when fewer than two figures can be
        summed.
    """
    contingents = [c for c in components if not c.arm]
    arms = [c for c in components if c.arm]
    mixed = bool(contingents) and bool(arms)
    cross = mixed and _fully_qualified(components)
    chosen = (
        components if cross else max((contingents, arms), key=lambda part: sum(c.low for c in part))
    )
    kept, repeated, qualified_sum = _collapse_repeats(chosen)
    # Repeats of one label ("10,000 garrison", "6,000 garrison") cannot be
    # summed, but still show the side had at least the larger figure.
    # A lone labelled headcount beside an unmeasured formation is a floor too.
    lone_floor = (
        GAP_FORMATIONS in gap
        and len(kept) == 1
        and not kept[0].arm
        and kept[0].low >= MIN_SUMMED_HEADCOUNT
    )
    if len(kept) < 2 and not ((repeated and kept) or lone_floor):
        return []

    closed = not (mixed or repeated or qualified_sum or gap or any(c.is_open for c in kept))
    scopes = {c.reports[0].scope for c in kept}
    base = TroopReport(
        side_label=side_label,
        reported_value=sum(c.low for c in kept),
        provenance=provenance,
        branch="total",
        scope=scopes.pop() if len(scopes) == 1 else "unknown",
        is_estimate=any(c.reports[0].is_estimate for c in kept),
        page_or_section=DERIVED_ORIGIN,
    )
    low_total = sum(c.low for c in kept)
    high_total = sum(c.high for c in kept)
    if not closed:
        record("partial_floors")
        for reason in sorted(gap):
            record(_FLOOR_EVENTS[reason])
        if "arm" in repeated:
            # Reconcile's lone-branch promotion would otherwise count the arm
            # with the under-count offset; a refit reads these to check.
            record("arm_repeat_floors")
            logger.info(
                "derived_sum_arm_repeat_floor",
                battle=provenance.source_title,
                side=side_label,
                floor=sum(c.low for c in kept),
                arms=sorted({c.arm for c in kept if c.arm}),
            )
        for flag, event in ((qualified_sum, "qualified_repeat"), (cross, "cross_partition")):
            if flag:
                record(f"{event}_sums")
                logger.info(
                    f"derived_sum_{event}_sum",
                    battle=provenance.source_title,
                    side=side_label,
                    floor=low_total,
                )
        head = f"derived: partial sum of {len(kept)} component figures, a lower bound: "
        return [
            replace(
                base,
                is_lower_bound=True,
                extracted_context=_context(kept, head, [low_total]),
            )
        ]
    head = f"derived: closed sum of {len(kept)} whole-side figures: "
    if not any(c.is_range for c in kept):
        record("closed_points")
        return [replace(base, extracted_context=_context(kept, head, [low_total]))]
    record("closed_range_pairs")
    context = _context(kept, head, [low_total, high_total])
    return [
        replace(base, is_lower_bound=True, extracted_context=context),
        replace(
            base,
            reported_value=high_total,
            is_upper_bound=True,
            extracted_context=context,
        ),
    ]
