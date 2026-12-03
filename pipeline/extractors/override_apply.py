"""
Apply the extract stage's manual overrides to the merged battle records.

``config/overrides.yaml`` entries of kind ``outcome``, ``battle_date``,
``side_polity``, ``battle_split``, ``troop_report_drop`` and ``troop_strength`` are
applied to the in-memory
:class:`BattleExtraction` list after extraction and before anything is written, so
``data/processed/*.jsonl`` (which resolve reads) and the database both carry the
correction. The stage
runs this on every run, after its own logic, so a re-run never undoes it.

A ``battle_split`` entry is acted on earlier, while the article is extracted
(it replaces the parent record with one record per part); here it is only
checked and reported: it matched when every part's child record exists.
Outcome, date and polity entries may target a child by its ``<parent>#<key>``
slug.

An entry that cannot be applied is reported unmatched with a reason and
changes nothing: each entry is checked in full before the first mutation.

Removing a ``side_polity`` or ``battle_date`` entry does not revert the stored
value when extract itself supplies none for that field: the database write
COALESCEs polity and ``date_start`` (see ``store.py``), so the old value stays.
Reverting needs a fresh extract into a clean database or a manual reset. An
outcome entry is different, because extract owns ``outcome`` and clears it.

This module is not re-exported from ``pipeline.extractors``: ``pipeline.overrides``
imports ``pipeline.extractors.dates``, so the package importing it back would be
a cycle.
"""

from __future__ import annotations

from collections.abc import Callable, Sequence
from typing import Final

import structlog

from pipeline.extractors.dates import astronomical_year, parse_date_text
from pipeline.extractors.derived_sum import DERIVED_ORIGIN
from pipeline.extractors.records import (
    BattleExtraction,
    MissingField,
    Provenance,
    SideExtraction,
    TroopReport,
)
from pipeline.extractors.split import SplitPart, child_slug
from pipeline.extractors.store import OVERRIDE_SOURCE_PREFIX
from pipeline.overrides import OverrideEntry, OverrideReport

__all__ = [
    "MANUAL_OUTCOME_METHOD",
    "apply_extract_overrides",
    "carries_override",
    "outcome_override_slugs",
    "split_parts_by_slug",
]

logger = structlog.get_logger()

# Recorded on BattleExtraction.outcome_method for outcomes an override set.
MANUAL_OUTCOME_METHOD: Final[str] = "manual"

_OUTCOME_GAP_FIELDS: Final[frozenset[str]] = frozenset({"outcome", "outcome_level"})
_DATE_GAP_FIELDS: Final[frozenset[str]] = frozenset({"date_start"})
_UNPARSED_DATE_STATUS: Final[str] = "unparsed_date"
# Disagreement.field_name values each override kind settles, so the battle
# stops being flagged for a conflict the override resolved.
_OUTCOME_DISAGREEMENT_FIELDS: Final[frozenset[str]] = frozenset(
    {"victor", "outcome_level", "outcome"}
)
_DATE_DISAGREEMENT_FIELDS: Final[frozenset[str]] = frozenset(
    {"date_start", "date_end", "date_precision"}
)
_NOTE_PREFIX: Final[str] = "override "
_WIN_LEVELS: Final[frozenset[str]] = frozenset({"decisive_victory", "victory", "pyrrhic_victory"})


def _norm(text: str) -> str:
    """Return the comparison form of a slug or side label (strip + casefold)."""
    return text.strip().casefold()


def outcome_override_slugs(entries: Sequence[OverrideEntry]) -> frozenset[str]:
    """List the battles an outcome override targets, in comparison form.

    The stage uses this before extraction to skip the outcome LLM request for
    a battle whose outcome is already decided by hand: that request would
    defer and halt the pipeline for nothing.

    Args:
        entries: The extract stage's override entries.

    Returns:
        Normalised battle slugs.
    """
    return frozenset(_norm(e.target["battle"]) for e in entries if e.kind == "outcome")


def split_parts_by_slug(entries: Sequence[OverrideEntry]) -> dict[str, tuple[SplitPart, ...]]:
    """List the articles a ``battle_split`` entry splits, with their parts.

    Args:
        entries: The extract stage's override entries.

    Returns:
        Normalised parent slug to its parts, in the entry's order.
    """
    return {
        _norm(e.target["battle"]): tuple(SplitPart(**part) for part in e.value)
        for e in entries
        if e.kind == "battle_split"
    }


def _check_split(entry: OverrideEntry, by_slug: dict[str, BattleExtraction]) -> str | None:
    """Return an unmatched reason unless every part's child record exists."""
    children = [child_slug(entry.target["battle"], SplitPart(**part)) for part in entry.value]
    absent = [slug for slug in children if _norm(slug) not in by_slug]
    if absent:
        return f"battle not found (no record for {absent})"
    return None


def _sides_by_label(battle: BattleExtraction) -> dict[str, list[SideExtraction]]:
    grouped: dict[str, list[SideExtraction]] = {}
    for side in battle.sides:
        grouped.setdefault(_norm(side.label), []).append(side)
    return grouped


def _decided_level(levels: Sequence[str]) -> str | None:
    """Summarise per-side outcomes as a battle-level outcome, or None if mixed."""
    winners = [level for level in levels if level in _WIN_LEVELS]
    if len(winners) == 1:
        return winners[0]
    if levels and len(set(levels)) == 1 and levels[0] == "indecisive":
        return "indecisive"
    return None


def _apply_outcome(entry: OverrideEntry, battle: BattleExtraction) -> str | None:
    """Set every side's outcome; return an unmatched reason, or None when applied."""
    grouped = _sides_by_label(battle)
    wanted = {_norm(label): level for label, level in entry.value.items()}
    if set(wanted) != set(grouped):
        shown = {_norm(label): label for label in entry.value}
        absent = sorted(shown[k] for k in set(wanted) - set(grouped))
        extra = sorted(grouped[k][0].label for k in set(grouped) - set(wanted))
        return (
            f"side labels differ: override names {absent} which the battle lacks; "
            f"battle has {extra} which the override omits"
        )
    for key, level in wanted.items():
        for side in grouped[key]:
            side.outcome = level
    battle.outcome_method = MANUAL_OUTCOME_METHOD
    # The merge's battle-level grade described the outcome it decided, not this one.
    battle.facts.outcome_level = _decided_level(list(wanted.values()))
    # An outcome gap would tell later stages the outcome is missing, and imputation
    # would then overwrite a decided one.
    battle.missing = [m for m in battle.missing if m.field_name not in _OUTCOME_GAP_FIELDS]
    battle.disagreements = [
        d for d in battle.disagreements if d.field_name not in _OUTCOME_DISAGREEMENT_FIELDS
    ]
    return None


def _date_sort_key(literal: str) -> tuple[int, int, int]:
    """Order date literals chronologically, BC-aware (no datetime.date)."""
    year = astronomical_year(literal)
    if year is None:
        raise ValueError(f"not a date literal: {literal!r}")
    return year, int(literal[5:7]), int(literal[8:10])


def _apply_battle_date(entry: OverrideEntry, battle: BattleExtraction) -> str | None:
    """Set the battle's dates; return an unmatched reason, or None when applied."""
    start = parse_date_text(entry.value["start"])
    if start is None:
        return f"start {entry.value['start']!r} is not a date the extractor can represent"
    if start.date_end is not None:
        return f"start {entry.value['start']!r} names a range; give one date and use end"

    end_literal: str | None = None
    if entry.value["end"] is not None:
        end = parse_date_text(entry.value["end"])
        if end is None:
            return f"end {entry.value['end']!r} is not a date the extractor can represent"
        if end.date_end is not None or end.precision != "day":
            return f"end {entry.value['end']!r} must be one full day (YYYY-MM-DD)"
        end_literal = end.date_start
        if _date_sort_key(end_literal) < _date_sort_key(start.date_start):
            return f"end {end_literal} is before start {start.date_start}"

    facts = battle.facts
    facts.date_start = start.date_start
    facts.date_end = end_literal
    facts.date_precision = entry.value["precision"]
    # Only the entry's own wording ("c. 1812") makes a curated date approximate.
    facts.date_circa = True if start.circa else None
    battle.missing = [m for m in battle.missing if m.field_name not in _DATE_GAP_FIELDS]
    # The infobox date the parser gave up on no longer flags the battle for review.
    battle.failures = [f for f in battle.failures if f.status != _UNPARSED_DATE_STATUS]
    battle.disagreements = [
        d for d in battle.disagreements if d.field_name not in _DATE_DISAGREEMENT_FIELDS
    ]
    return None


def _apply_side_polity(entry: OverrideEntry, battle: BattleExtraction) -> str | None:
    """Set the side's polity; return an unmatched reason, or None when applied."""
    sides = _sides_by_label(battle).get(_norm(entry.target["side"]))
    if sides is None:
        known = sorted(s.label for s in battle.sides)
        return f"side {entry.target['side']!r} not found in battle (sides: {known})"
    for side in sides:
        side.polity = str(entry.value)
    return None


_TROOP_GAP_FIELD: Final[str] = "troop_total"
# The label reconcile reads to treat a figure as the modern-scholarly anchor
# (pipeline.extractors.textnorm.MODERN_ESTIMATE_PATTERN). The supersede rule
# then drops the side's other totals, so no second exclusion mechanism exists.
_MODERN_LABEL: Final[str] = "(modern estimates)"


def _apply_troop_strength(entry: OverrideEntry, battle: BattleExtraction) -> str | None:
    """Add the curated figure to the side as modern-scholarly troop report rows.

    A point becomes one row. A range becomes a lower and an upper bound row
    sharing one context, the shape the infobox parser writes for a labelled
    range, which reconcile merges into one observation. A floor becomes one
    lower-bound row with no upper end; reconcile load classes override floors
    as ``derived_partial``. The side's own
    extracted rows stay; reconcile load supersedes them.

    Returns:
        An unmatched reason, or None when applied.
    """
    sides = _sides_by_label(battle).get(_norm(entry.target["side"]))
    if sides is None:
        known = sorted(s.label for s in battle.sides)
        return f"side {entry.target['side']!r} not found in battle (sides: {known})"
    value = entry.value
    if "point" in value:
        figure = f"{value['point']:,}"
    elif "floor" in value:
        figure = f"{value['floor']:,}"
    else:
        figure = f"{value['low']:,}-{value['high']:,}"
    provenance = Provenance(
        source_type="manual_entry",
        extraction_method="manual",
        source_ref=f"{OVERRIDE_SOURCE_PREFIX}{entry.id}",
        source_title=entry.source,
    )
    for side in sides:
        if "point" in value:
            rows = [(float(value["point"]), False, False)]
        elif "floor" in value:
            rows = [(float(value["floor"]), True, False)]
        else:
            rows = [(float(value["low"]), True, False), (float(value["high"]), False, True)]
        for reported, is_lower, is_upper in rows:
            side.troop_reports.append(
                TroopReport(
                    side_label=side.label,
                    reported_value=reported,
                    provenance=provenance,
                    branch="total",
                    scope=entry.scope or "unknown",
                    is_estimate=True,
                    is_upper_bound=is_upper,
                    is_lower_bound=is_lower,
                    extracted_context=f"{figure} {_MODERN_LABEL}",
                    page_or_section=f"override:{entry.id}",
                )
            )
    labels = {_norm(side.label) for side in sides}
    battle.missing = [
        m
        for m in battle.missing
        if not (
            m.field_name == _TROOP_GAP_FIELD
            and m.side_label is not None
            and _norm(m.side_label) in labels
        )
    ]
    return None


# Mirrors pipeline.reconcilers.load: a total counts; so does a lone personnel
# arm (_PROMOTABLE_BRANCHES) when it is the side's only branch and no ``other``
# row blocks the promotion. Equipment and naval rows never are an estimate.
_ARM_BRANCHES: Final[frozenset[str]] = frozenset({"infantry", "cavalry", "irregular"})
_MIN_ESTIMATE: Final[float] = 100.0


def _has_troop_estimate(side: SideExtraction) -> bool:
    """Whether reconcile could read a force estimate from the side's remaining rows.

    Args:
        side: The side after a drop.

    Returns:
        True when a plausible-size, non-population total row remains, or the
        side's live rows name exactly one promotable arm and no ``other``
        branch. An equipment-only or tiny leftover is not an estimate, so the
        side's gap must come back.
    """
    live = [r for r in side.troop_reports if r.reported_value > 0 and r.scope != "population"]
    if any(r.branch == "total" and r.reported_value >= _MIN_ESTIMATE for r in live):
        return True
    if any(r.branch == "other" for r in live):
        return False
    arms = [r for r in live if r.branch in _ARM_BRANCHES]
    return len({r.branch for r in arms}) == 1 and any(
        r.reported_value >= _MIN_ESTIMATE for r in arms
    )


def _is_derived_component(report: TroopReport, side: SideExtraction) -> bool:
    """Whether a derived total on the side was summed from this report.

    Args:
        report: A non-derived troop report of the side.
        side: The side holding it.

    Returns:
        True when a derived row from the same source quotes the report's
        context or its figure, so removing the report would leave a stale sum.
    """
    figure = f"{report.reported_value:,.0f}"
    return any(
        derived.page_or_section == DERIVED_ORIGIN
        and derived.provenance == report.provenance
        and (
            report.extracted_context in derived.extracted_context
            or figure in derived.extracted_context
        )
        for derived in side.troop_reports
    )


def _apply_troop_report_drop(entry: OverrideEntry, battle: BattleExtraction) -> str | None:
    """Remove one extracted troop report from a side, leaving the rest alone.

    The report is matched by its extracted context (casefolded, exact) among
    the side's non-derived rows of any branch. Exactly one row must match, and
    it must not be a component of a derived total. A side left without a
    troop estimate (no total or promotable-arm row of plausible size) gets its
    ``troop_total`` gap back, the inverse of :func:`_apply_troop_strength`.

    Returns:
        An unmatched reason, or None when applied.
    """
    sides = _sides_by_label(battle).get(_norm(entry.target["side"]))
    if sides is None:
        known = sorted(s.label for s in battle.sides)
        return f"side {entry.target['side']!r} not found in battle (sides: {known})"
    wanted = _norm(entry.target["report"])
    matches = [
        (side, report)
        for side in sides
        for report in side.troop_reports
        if report.page_or_section != DERIVED_ORIGIN and _norm(report.extracted_context) == wanted
    ]
    if len(matches) != 1:
        return (
            f"report {entry.target['report']!r} matched {len(matches)} troop rows "
            f"on side {entry.target['side']!r}; exactly one is required"
        )
    side, report = matches[0]
    if _is_derived_component(report, side):
        return (
            f"report {entry.target['report']!r} is a component of the side's derived total; "
            "dropping it would leave a stale sum"
        )
    side.troop_reports = [r for r in side.troop_reports if r is not report]
    battle.notes.append(
        f"{_NOTE_PREFIX}{entry.id} dropped troop report {report.extracted_context!r} "
        f"({report.reported_value:,.0f}) from side {side.label!r}"
    )
    if not _has_troop_estimate(side) and not any(
        m.field_name == _TROOP_GAP_FIELD
        and m.side_label is not None
        and _norm(m.side_label) == _norm(side.label)
        for m in battle.missing
    ):
        battle.missing.append(MissingField(field_name=_TROOP_GAP_FIELD, side_label=side.label))
    return None


_APPLIERS: Final[dict[str, Callable[[OverrideEntry, BattleExtraction], str | None]]] = {
    "outcome": _apply_outcome,
    "battle_date": _apply_battle_date,
    "side_polity": _apply_side_polity,
    "troop_report_drop": _apply_troop_report_drop,
    "troop_strength": _apply_troop_strength,
}


def carries_override(battle: BattleExtraction) -> bool:
    """Report whether an override was applied to the battle this run.

    Args:
        battle: A merged battle after :func:`apply_extract_overrides`.

    Returns:
        True when an applied-override note is on the record. The note is used
        rather than a new field so ``battles.jsonl`` keeps its schema.
    """
    return any(n.startswith(_NOTE_PREFIX) and " applied (" in n for n in battle.notes)


def apply_extract_overrides(
    battles: Sequence[BattleExtraction],
    entries: Sequence[OverrideEntry],
    report: OverrideReport,
) -> dict[str, OverrideEntry]:
    """Apply the extract override entries to the merged battles, in place.

    Every entry is reported to ``report`` exactly once, applied or unmatched.

    Args:
        battles: This run's merged battle records; modified in place.
        entries: The extract stage's entries, in file order.
        report: The run's report, which the ``overrides_gate`` check reads.

    Returns:
        The applied outcome entries by battle slug, for the outcome provenance
        the database write attaches.
    """
    by_slug: dict[str, BattleExtraction] = {}
    for battle in battles:
        by_slug.setdefault(_norm(battle.slug), battle)

    outcome_entries: dict[str, OverrideEntry] = {}
    # A drop runs before any troop_strength entry, so it can never match the
    # manual row a curated figure adds. The sort is stable: file order is kept.
    for entry in sorted(entries, key=lambda e: e.kind != "troop_report_drop"):
        if entry.kind == "battle_split":
            reason = _check_split(entry, by_slug)
            if reason is not None:
                report.unmatched(entry, reason)
                continue
            report.applied(entry)
            logger.info(
                "override_applied", id=entry.id, kind=entry.kind, slug=entry.target["battle"]
            )
            continue
        target = by_slug.get(_norm(entry.target["battle"]))
        if target is None:
            report.unmatched(entry, "battle not found")
            continue
        reason = _APPLIERS[entry.kind](entry, target)
        if reason is not None:
            report.unmatched(entry, reason)
            continue
        target.notes.append(f"{_NOTE_PREFIX}{entry.id} applied ({entry.kind})")
        report.applied(entry)
        if entry.kind == "outcome":
            outcome_entries[target.slug] = entry
        logger.info("override_applied", id=entry.id, kind=entry.kind, slug=target.slug)
    return outcome_entries
