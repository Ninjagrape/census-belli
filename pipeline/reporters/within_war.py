"""Within-war WAR, within-war ranks and within-component ranks (handover-log 43, section 5).

Nothing here is a new model quantity. A general's within-war WAR in war ``k`` is
the sum over their battles with ``battles.war_id = k`` of
``war_contribution * aggregation_weight``, read from ``battle_war_details``.
Ranks are on those sums; the rank interval comes from the model stage's pooled
(general, war) draws when the run has them.

Only generals with at least ``min_battles`` credited battles in the war are
ranked in it, so the denominator excludes thin records as the global table does.
Battles with no war form a "no war recorded" bucket that is listed, never ranked.
"""

from __future__ import annotations

from collections.abc import Iterable, Mapping, Sequence
from dataclasses import dataclass
from typing import Final

import numpy as np
import structlog

from pipeline.modelers.aggregation import within_war_ranks
from pipeline.reporters.records import BattleDetail, PooledPairDraws

__all__ = [
    "NO_WAR_LABEL",
    "PrimaryWar",
    "WithinWarRow",
    "WithinWarTables",
    "build_within_war",
    "component_ranks",
    "ordinal",
]

log = structlog.get_logger(__name__)

NO_WAR_LABEL: Final[str] = "no war recorded"
_TEEN_START, _TEEN_END = 11, 13
_SUFFIX: Final[dict[int, str]] = {1: "st", 2: "nd", 3: "rd"}


@dataclass(frozen=True)
class WithinWarRow:
    """One general in one war.

    Attributes:
        war_id: ``battles.war_id``, or None for the no-war bucket.
        war_name: The war's name, or :data:`NO_WAR_LABEL`.
        general_id: The general.
        name: The general's name.
        total: Sum of ``war_contribution * aggregation_weight`` over the
            general's battles in the war.
        weight_sum: Sum of the aggregation weights, the primary-war criterion.
        n_battles: Credited battles in the war.
        rank: Rank in the war among generals with at least ``min_battles``
            there (1 is best); None when unranked.
        n_ranked: Generals ranked in the war; None when unranked.
        rank_lo: 5th percentile of the per-draw within-war rank, or None.
        rank_hi: 95th percentile of the per-draw within-war rank, or None.
    """

    war_id: int | None
    war_name: str
    general_id: int
    name: str
    total: float
    weight_sum: float
    n_battles: int
    rank: int | None = None
    n_ranked: int | None = None
    rank_lo: float | None = None
    rank_hi: float | None = None


@dataclass(frozen=True)
class PrimaryWar:
    """A general's primary war: the war with the largest summed aggregation weight."""

    war_id: int
    war_name: str
    rank: int
    n_ranked: int

    @property
    def label(self) -> str:
        """``3rd of 212, American Civil War``."""
        return f"{ordinal(self.rank)} of {self.n_ranked}, {self.war_name}"


@dataclass(frozen=True)
class WithinWarTables:
    """Every war's ranked rows, the no-war bucket and each general's primary war.

    Attributes:
        wars: ``war_id -> rows`` best rank first; wars with no ranked general
            are absent.
        no_war: Rows of the no-war bucket (unranked), by general id.
        primary: ``general_id -> primary war`` for generals ranked in a war.
    """

    wars: Mapping[int, tuple[WithinWarRow, ...]]
    no_war: tuple[WithinWarRow, ...]
    primary: Mapping[int, PrimaryWar]


def ordinal(n: int) -> str:
    """``1st``, ``2nd``, ``3rd``, ``11th``.

    Args:
        n: A positive integer.

    Returns:
        The ordinal text.
    """
    if _TEEN_START <= n % 100 <= _TEEN_END:
        return f"{n}th"
    return f"{n}{_SUFFIX.get(n % 10, 'th')}"


def _totals(
    battles: Mapping[int, Sequence[BattleDetail]],
) -> dict[tuple[int, int | None], list[BattleDetail]]:
    out: dict[tuple[int, int | None], list[BattleDetail]] = {}
    for general_id, rows in battles.items():
        for b in rows:
            out.setdefault((general_id, b.war_id), []).append(b)
    return out


def _rank_rows(rows: list[WithinWarRow]) -> list[WithinWarRow]:
    """Rank one war's eligible rows on the weighted total, ties to the lower general id."""
    ordered = sorted(rows, key=lambda r: (-r.total, r.general_id))
    return [
        WithinWarRow(**{**r.__dict__, "rank": i, "n_ranked": len(ordered)})
        for i, r in enumerate(ordered, start=1)
    ]


def _with_intervals(
    ranked: Mapping[int, list[WithinWarRow]], pair_draws: PooledPairDraws | None
) -> dict[int, list[WithinWarRow]]:
    """Add 5th-95th percentile rank intervals where every ranked pair has draws."""
    if pair_draws is None:
        return dict(ranked)
    out: dict[int, list[WithinWarRow]] = {}
    missing_wars: list[int] = []
    for war, rows in ranked.items():
        columns = [pair_draws.draws.get((r.general_id, war)) for r in rows]
        if any(c is None for c in columns):
            out[war] = rows
            missing_wars.append(war)
            continue
        draws = np.stack([c for c in columns if c is not None], axis=1)
        mean = np.array([r.total for r in rows])
        _, _, lo, hi = within_war_ranks(np.full(len(rows), war), mean, draws)
        out[war] = [
            WithinWarRow(**{**r.__dict__, "rank_lo": float(lo[i]), "rank_hi": float(hi[i])})
            for i, r in enumerate(rows)
        ]
    if missing_wars:
        # Intervals are dropped for these wars; say so once rather than per row.
        log.warning("within_war_pair_draws_missing", war_ids=sorted(missing_wars))
    return out


def _primary(rows_by_war: Mapping[int, Iterable[WithinWarRow]]) -> dict[int, PrimaryWar]:
    """Largest summed weight wins; ties go to the larger within-war WAR, then the lower war id."""
    best: dict[int, WithinWarRow] = {}
    for rows in rows_by_war.values():
        for r in rows:
            cur = best.get(r.general_id)
            key = (r.weight_sum, r.total, -(r.war_id or 0))
            if cur is None or key > (cur.weight_sum, cur.total, -(cur.war_id or 0)):
                best[r.general_id] = r
    return {
        g: PrimaryWar(int(r.war_id or 0), r.war_name, int(r.rank or 0), int(r.n_ranked or 0))
        for g, r in best.items()
    }


def build_within_war(
    battles: Mapping[int, Sequence[BattleDetail]],
    names: Mapping[int, str],
    *,
    min_battles: int,
    pair_draws: PooledPairDraws | None = None,
) -> WithinWarTables:
    """Aggregate battle rows into within-war totals and rank them.

    Args:
        battles: Per-battle rows by general.
        names: ``general_id -> name``.
        min_battles: Fewest credited battles in a war to be ranked in it.
        pair_draws: The run's pooled (general, war) draws, for rank intervals.

    Returns:
        The within-war tables.
    """
    eligible: dict[int, list[WithinWarRow]] = {}
    no_war: list[WithinWarRow] = []
    for (general_id, war), rows in _totals(battles).items():
        war_name = next((b.war_name for b in rows if b.war_name), None)
        row = WithinWarRow(
            war_id=war,
            war_name=NO_WAR_LABEL if war is None else (war_name or f"war {war}"),
            general_id=general_id,
            name=names.get(general_id, ""),
            total=float(sum(b.expected_war * b.aggregation_weight for b in rows)),
            weight_sum=float(sum(b.aggregation_weight for b in rows)),
            n_battles=len(rows),
        )
        if war is None:
            no_war.append(row)
        elif row.n_battles >= min_battles:
            eligible.setdefault(war, []).append(row)
    ranked = _with_intervals({w: _rank_rows(rs) for w, rs in eligible.items()}, pair_draws)
    tables = {w: tuple(rs) for w, rs in sorted(ranked.items())}
    return WithinWarTables(
        wars=tables,
        no_war=tuple(sorted(no_war, key=lambda r: r.general_id)),
        primary=_primary(tables),
    )


def component_ranks(
    totals: Mapping[int, float | None], components: Mapping[int, int | None]
) -> dict[int, tuple[int, int]]:
    """Rank of each general's weighted total among generals of the same component.

    Args:
        totals: ``general_id -> total WAR`` for the generals to rank (the
            headline set); None totals are skipped.
        components: ``general_id -> comparison component id``.

    Returns:
        ``general_id -> (rank, n in component)``, 1 is best, ties to the lower
        general id. Generals with no component are omitted.
    """
    groups: dict[int, list[tuple[float, int]]] = {}
    for general_id, total in totals.items():
        comp = components.get(general_id)
        if total is not None and comp is not None:
            groups.setdefault(comp, []).append((total, general_id))
    out: dict[int, tuple[int, int]] = {}
    for members in groups.values():
        for i, (_, general_id) in enumerate(sorted(members, key=lambda m: (-m[0], m[1])), 1):
            out[general_id] = (i, len(members))
    return out
