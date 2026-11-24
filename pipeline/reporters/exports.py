"""Flat and nested exports of the ranking: the data behind every other output."""

from __future__ import annotations

import csv
import io
import json
from collections.abc import Mapping
from pathlib import Path
from typing import Any, Final

from pipeline.reporters.atomic import write_text_atomic
from pipeline.reporters.disclosures import interval_method_note
from pipeline.reporters.records import BattleDetail
from pipeline.reporters.tables import RankedGeneral
from pipeline.reporters.view import ReportView
from pipeline.reporters.within_war import NO_WAR_LABEL, WithinWarRow

__all__ = [
    "CSV_COLUMNS",
    "SCHEMA_VERSION",
    "build_payload",
    "read_csv_rows",
    "write_rankings_csv",
    "write_rankings_json",
]

SCHEMA_VERSION: Final[int] = 2

# CSV text columns a spreadsheet could read as a formula; numbers are never prefixed.
TEXT_COLUMNS: Final[frozenset[str]] = frozenset({"name", "wikidata_id"})
FORMULA_PREFIXES: Final[tuple[str, ...]] = ("=", "+", "-", "@", "\t", "\r")

CSV_COLUMNS: Final[tuple[str, ...]] = (
    "rank",
    "headline_rank",
    "general_id",
    "name",
    "wikidata_id",
    "headline",
    "provisional",
    "n_battles",
    "effective_battles",
    "n_uncredited_battles",
    "first_year",
    "last_year",
    "total_war",
    "war_per_battle",
    "war_sd",
    "war_ci_lo",
    "war_ci_hi",
    "war_interval_method",
    "p_above_next_rank",
    "overlaps_next_rank",
    "skill_mean",
    "skill_median",
    "skill_sd",
    "skill_ci95_lo",
    "skill_ci95_hi",
    "skill_ci90_lo",
    "skill_ci90_hi",
    "component_id",
    "primary_war",
    "primary_war_rank",
    "primary_war_n",
    "component_rank",
    "component_n",
    "thin_record",
    "model_dependent_rank",
    "pooled_rank",
    "joint_rank",
)

LABELS: Final[dict[str, str]] = {
    "total_war": "Density-weighted expected WAR (total)",
    "war_per_battle": "Expected WAR per battle (unweighted mean; times battles is not total WAR)",
    "weighted_war": "Battle's contribution to total WAR: expected WAR times aggregation weight",
    "aggregation_weight": "Density weight of the battle (1 for no down-weighting)",
    "within_war_rank_interval": (
        "5th to 95th percentile of the general's rank within the war across posterior draws"
    ),
    "war_ci": (
        "95% credible interval on total WAR; war_interval_method says whether it is the stored "
        "posterior interval or, for older runs, a normal approximation (total WAR plus or "
        "minus z times war_sd)"
    ),
    "thin_record": (
        "True for a general in the leading top-N headline rows with fewer credited battles than "
        "the thin-record threshold; their rank rests on little evidence"
    ),
    "model_dependent_rank": (
        "True when the pooled-fit rank and the joint latent-troops comparator rank differ by "
        "more than the rank-gap threshold, for the top flag_top_n generals only (false below "
        "that); empty when the run left no comparator ranks"
    ),
    "p_above_next_rank": (
        "Share of posterior draws in which WAR exceeds that of the next-ranked general"
    ),
    "expected_score_model": "Expected score (model)",
    "expected_score_replacement": "Expected score (replacement)",
    "actual_outcome": "Actual outcome (1 win, 0.5 draw, 0 loss)",
}


def _scalars(g: RankedGeneral, view: ReportView) -> dict[str, Any]:
    """The per-general fields shared by the CSV and the JSON, full precision."""
    e, r = g.estimate, g.rubin
    provisional = view.provisional
    primary = None if view.within_war is None else view.within_war.primary.get(e.general_id)
    comp = view.component_rank.get(e.general_id)
    return {
        "rank": g.rank,
        "headline_rank": g.headline_rank,
        "general_id": e.general_id,
        "name": e.name,
        "wikidata_id": e.wikidata_id,
        "headline": g.is_headline,
        "provisional": provisional,
        "n_battles": e.n_battles,
        "effective_battles": r.effective_battles,
        "n_uncredited_battles": r.n_uncredited_battles,
        "first_year": r.first_year,
        "last_year": r.last_year,
        "total_war": e.total_war,
        "war_per_battle": e.war_per_battle,
        "war_sd": e.war_sd,
        "war_ci_lo": g.war_lo,
        "war_ci_hi": g.war_hi,
        "war_interval_method": (
            None
            if g.war_lo is None
            else ("normal_approx" if g.war_interval_approx else "posterior")
        ),
        "p_above_next_rank": g.p_above_next,
        "overlaps_next_rank": g.overlaps_next,
        "skill_mean": e.skill_mean,
        "skill_median": e.skill_median,
        "skill_sd": e.skill_sd,
        "skill_ci95_lo": e.skill_ci_lo,
        "skill_ci95_hi": e.skill_ci_hi,
        "skill_ci90_lo": e.skill_ci90_lo,
        "skill_ci90_hi": e.skill_ci90_hi,
        "component_id": r.component_id,
        "primary_war": None if primary is None else primary.war_name,
        "primary_war_rank": None if primary is None else primary.rank,
        "primary_war_n": None if primary is None else primary.n_ranked,
        "component_rank": None if comp is None else comp[0],
        "component_n": None if comp is None else comp[1],
        "thin_record": g.thin_record if g.is_headline else None,
        "model_dependent_rank": g.model_dependent_rank,
        "pooled_rank": None if g.joint_ranks is None else g.joint_ranks.pooled_rank,
        "joint_rank": None if g.joint_ranks is None else g.joint_ranks.joint_rank,
    }


def _cell(value: Any, precision: int, *, text: bool = False) -> str:
    if value is None:
        return ""
    if text:
        plain = str(value)
        return f"'{plain}" if plain.startswith(FORMULA_PREFIXES) else plain
    if isinstance(value, bool):
        return "true" if value else "false"
    if isinstance(value, float):
        return repr(round(value, precision))
    return str(value)


def write_rankings_csv(path: Path, view: ReportView) -> int:
    """Write every headline and under-determined general, one row each.

    Under-determined rows have an empty ``rank``. Floats are rounded to
    ``export_float_precision``; the JSON keeps them whole. A text cell that
    starts with ``=``, ``+``, ``-`` or ``@`` gets a leading single quote so a
    spreadsheet does not run it as a formula.

    Args:
        path: Destination file.
        view: The report view.

    Returns:
        The number of data rows written.
    """
    rows = (*view.headline, *view.under_determined)
    precision = view.params.export_float_precision
    buffer = io.StringIO(newline="")
    writer = csv.writer(buffer, lineterminator="\n")
    writer.writerow(CSV_COLUMNS)
    for g in rows:
        fields = _scalars(g, view)
        writer.writerow([_cell(fields[c], precision, text=c in TEXT_COLUMNS) for c in CSV_COLUMNS])
    write_text_atomic(path, buffer.getvalue())
    return len(rows)


def read_csv_rows(path: Path) -> list[dict[str, str]]:
    """Read an exported CSV back, for the stage's own consistency gate.

    Args:
        path: The CSV.

    Returns:
        One dict per data row.
    """
    with path.open(encoding="utf-8", newline="") as handle:
        return list(csv.DictReader(handle))


def _battle(b: BattleDetail) -> dict[str, Any]:
    return {
        "battle_id": b.battle_id,
        "battle": b.battle_name,
        "year": b.year,
        "polity": b.polity,
        "side_outcome": b.side_outcome,
        "command_role": b.command_role,
        "attribution_method": b.attribution_method,
        "attribution_weight": b.attribution_weight,
        "war_id": b.war_id,
        "war": b.war_name,
        "aggregation_weight": b.aggregation_weight,
        "expected_war": b.expected_war,
        "weighted_war": b.weighted_war,
        "expected_score_model": b.expected_score_model,
        "expected_score_replacement": b.expected_score_replacement,
        "actual_outcome": b.actual_outcome,
    }


def _sensitivity(view: ReportView, ids: set[int]) -> dict[str, Any] | None:
    ev = view.evaluation
    if ev is None:
        return None
    return {
        "variants": [
            {
                "name": v.name,
                "status": v.status,
                "message": v.message,
                "spearman_rho": v.spearman_rho,
                "top_overlap": v.top_overlap,
            }
            for v in ev.variants
        ],
        "ranks": {
            name: {str(g): r for g, r in table.items() if g in ids}
            for name, table in ev.sensitivity_ranks.items()
        },
    }


def _within_war_row(r: WithinWarRow) -> dict[str, Any]:
    return {
        "general_id": r.general_id,
        "name": r.name,
        "total": r.total,
        "n_battles": r.n_battles,
        "rank": r.rank,
        "n_ranked": r.n_ranked,
        "rank_lo": r.rank_lo,
        "rank_hi": r.rank_hi,
    }


def _within_war_payload(view: ReportView) -> dict[str, Any]:
    """Every war's ranked table for the explorer's war selector, plus the unranked bucket."""
    tables = view.within_war
    if tables is None:
        return {"wars": [], "no_war": []}
    wars = [
        {"war_id": war, "name": rows[0].war_name, "rows": [_within_war_row(r) for r in rows]}
        for war, rows in sorted(tables.wars.items(), key=lambda kv: (-len(kv[1]), kv[0]))
    ]
    return {
        "wars": wars,
        "no_war": [_within_war_row(r) for r in tables.no_war],
        "no_war_label": NO_WAR_LABEL,
        "min_battles": view.params.min_battles,
    }


def build_payload(
    view: ReportView, *, limit: int | None = None, coverage: Mapping[str, Any] | None = None
) -> dict[str, Any]:
    """The nested export: generals with per-battle detail, plus context.

    Each general carries every one of its battles, so the contributions sum to
    the stored total. ``rankings.json`` holds every general; only the explorer
    page passes a ``limit``.

    Args:
        view: The report view.
        limit: Cap on generals (headline first), or None for all of them.
        coverage: The coverage panels (``coverage_panels.build_panels``) for the
            explorer's coverage tab; empty when omitted.

    Returns:
        A JSON-serialisable dictionary.
    """
    everyone = (*view.headline, *view.under_determined)
    chosen = everyone if limit is None else everyone[:limit]
    ids = {g.estimate.general_id for g in chosen}
    generals = [
        {
            **_scalars(g, view),
            "battles": [_battle(b) for b in view.battles.get(g.estimate.general_id, ())],
        }
        for g in chosen
    ]
    return {
        "schema_version": SCHEMA_VERSION,
        "model_run_id": view.model_run_id,
        "evaluation_run_id": view.evaluation.model_run_id if view.evaluation else None,
        "provisional": view.provisional,
        "provisional_reasons": list(view.reasons),
        "ci_level": view.params.ci_level,
        "min_battles": view.params.min_battles,
        "thin_record_battles": view.params.thin_record_battles,
        "flag_top_n": view.params.flag_top_n,
        "rank_gap_places": view.params.rank_gap_places,
        "top_n": view.params.top_n,
        "z": view.z,
        "overlap_threshold": view.params.overlap_threshold,
        "overlap_method": interval_method_note(uses_normal_approx=view.uses_normal_approx),
        "labels": LABELS,
        "disclosures": list(view.disclosures),
        "coverage": dict(coverage or {}),
        "n_headline": len(view.headline),
        "n_under_determined": len(view.under_determined),
        "n_generals_total": len(everyone),
        "n_generals_shown": len(chosen),
        "generals": generals,
        "within_war": _within_war_payload(view),
        "sensitivity": _sensitivity(view, ids),
        "evaluation_unavailable": view.evaluation_reason or None,
    }


def write_rankings_json(path: Path, payload: Mapping[str, Any]) -> Path:
    """Write the nested export.

    Args:
        path: Destination file.
        payload: Output of :func:`build_payload`.

    Returns:
        The path.
    """
    return write_text_atomic(
        path, json.dumps(payload, indent=1, ensure_ascii=False, allow_nan=False)
    )
