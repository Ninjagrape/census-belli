"""Density-weighted aggregation of per-entry WAR into per-general totals.

Handover-log section 43. The likelihood and the per-entry xWAR stay as they
are; each commander entry ``e`` on battle ``b`` carries a fixed aggregation
weight ``a_e = min(1, (density_ref / d_b) ** power)``, where ``d_b`` counts the
included battles within ``window_years`` of ``b``'s year, divided by
``2 * window_years + 1``. The weights are constants shared by every draw and
round, so a weighted total is linear per draw and Rubin pooling, mixtures and
intervals apply to it unchanged.

Density uses integer years (``np.rint``, with an integrality check) so window
edges are exact. At the first and last years of the corpus the window is half
empty, which understates density there; this is accepted, not corrected.

An undated battle gets ``a = 1`` and counts towards nobody's density.

The pure functions here are numpy only and touch no database.
"""

from __future__ import annotations

from collections.abc import Mapping
from dataclasses import asdict, dataclass
from typing import Any, Final

import numpy as np

from pipeline.modelers.records import ModelDesign

__all__ = [
    "METHOD_CHOICES",
    "NO_WAR",
    "RULE_SINGLE",
    "SCOPE_CHOICES",
    "AggregationConfig",
    "aggregation_diagnostics",
    "battle_density",
    "battle_weight_map",
    "entry_density",
    "entry_weights",
    "general_war_pairs",
    "lowest_weight_outside_densest",
    "within_war_ranks",
]

METHOD_CHOICES: Final[tuple[str, ...]] = ("density", "none")
SCOPE_CHOICES: Final[tuple[str, ...]] = ("global", "component")
RULE_SINGLE: Final[str] = "rule_single"
# ``ModelDesign.war_id`` value of a battle with no ``battles.war_id``.
NO_WAR: Final[int] = -1
_INTEGER_TOLERANCE: Final[float] = 1e-9
_RANK_INTERVAL: Final[tuple[float, float]] = (5.0, 95.0)


@dataclass(frozen=True)
class AggregationConfig:
    """The ``war_aggregation`` block of the model configuration.

    Attributes:
        method: ``density`` or ``none`` (every weight 1).
        density_ref: Density at or below which a battle has weight 1.
        power: Exponent of the density ratio; 0 gives all ones.
        window_years: Half-width of the density window, in whole years.
        scope: ``global`` counts every included battle in the window;
            ``component`` counts only battles of the same comparison component.
        rule_single_scale: Multiplier on the weight of entries whose
            attribution method is exactly ``rule_single`` (directed and unclear
            sole commanders; never ``superior_partial``, which the likelihood
            already cuts); 1.0 leaves them alone.
    """

    method: str = "density"
    density_ref: float = 30.0
    power: float = 0.5
    window_years: int = 1
    scope: str = "global"
    rule_single_scale: float = 1.0

    def __post_init__(self) -> None:
        """Validate the fields.

        Raises:
            ValueError: On an unknown method or scope, ``density_ref <= 0``,
                ``power < 0``, ``window_years < 0`` or a scale outside (0, 1].
        """
        if self.method not in METHOD_CHOICES:
            raise ValueError(
                f"war_aggregation.method must be one of {METHOD_CHOICES}, got {self.method!r}"
            )
        if self.scope not in SCOPE_CHOICES:
            raise ValueError(
                f"war_aggregation.scope must be one of {SCOPE_CHOICES}, got {self.scope!r}"
            )
        if not self.density_ref > 0.0:
            raise ValueError(
                f"war_aggregation.density_ref must be positive, got {self.density_ref}"
            )
        if not self.power >= 0.0:
            raise ValueError(f"war_aggregation.power must be non-negative, got {self.power}")
        if self.window_years < 0:
            raise ValueError(
                f"war_aggregation.window_years must be non-negative, got {self.window_years}"
            )
        if not 0.0 < self.rule_single_scale <= 1.0:
            raise ValueError(
                f"war_aggregation.rule_single_scale must be in (0, 1], got {self.rule_single_scale}"
            )

    @classmethod
    def from_mapping(cls, values: Mapping[str, Any] | None) -> AggregationConfig:
        """Read the block, defaulting absent keys.

        Args:
            values: The ``war_aggregation`` mapping, or None for the defaults.

        Returns:
            The validated config.

        Raises:
            ValueError: On an unknown key or an invalid value.
        """
        values = dict(values or {})
        unknown = set(values) - set(cls.__dataclass_fields__)
        if unknown:
            raise ValueError(f"war_aggregation: unknown key(s) {sorted(unknown)}")
        base = cls()
        window = values.get("window_years", base.window_years)
        if isinstance(window, bool) or float(window) != int(window):
            raise ValueError(f"war_aggregation.window_years must be an integer, got {window!r}")
        return cls(
            method=str(values.get("method", base.method)),
            density_ref=float(values.get("density_ref", base.density_ref)),
            power=float(values.get("power", base.power)),
            window_years=int(window),
            scope=str(values.get("scope", base.scope)),
            rule_single_scale=float(values.get("rule_single_scale", base.rule_single_scale)),
        )

    def as_dict(self) -> dict[str, Any]:
        """The config as a plain mapping, for ``model_runs.config``."""
        return asdict(self)


def _integer_years(years: np.ndarray) -> np.ndarray:
    """Round dated years to integers, refusing a fractional year."""
    out = np.asarray(years, dtype=float)
    dated = ~np.isnan(out)
    rounded = np.rint(out[dated])
    if np.any(np.abs(out[dated] - rounded) > _INTEGER_TOLERANCE):
        raise ValueError("battle years must be whole numbers for the density window")
    out = out.copy()
    out[dated] = rounded
    return out


def battle_density(years: np.ndarray, window_years: int) -> np.ndarray:
    """Battles within ``window_years`` of each battle, over ``2 * window_years + 1``.

    The count includes the battle itself and both window edges. Undated
    battles (NaN) neither count towards anyone's density nor receive one.

    Args:
        years: Battle years, ``(n,)``, NaN when undated.
        window_years: Half-width of the window in years.

    Returns:
        ``(n,)`` densities, NaN for an undated battle.

    Raises:
        ValueError: If a dated year is not a whole number.
    """
    rounded = _integer_years(years)
    out = np.full(rounded.shape, np.nan)
    dated = ~np.isnan(rounded)
    if not dated.any():
        return out
    ordered = np.sort(rounded[dated])
    upper = np.searchsorted(ordered, rounded[dated] + window_years, side="right")
    lower = np.searchsorted(ordered, rounded[dated] - window_years, side="left")
    out[dated] = (upper - lower) / (2 * window_years + 1)
    return out


def _battle_of_entry(design: ModelDesign) -> np.ndarray:
    """Battle index per commander entry (side ``s`` belongs to battle ``s // 2``)."""
    return np.asarray(design.cmd_side // 2, dtype=np.int64)


def entry_density(
    design: ModelDesign, cfg: AggregationConfig, component_id: np.ndarray | None = None
) -> np.ndarray:
    """Density ``d`` of each commander entry's battle under the config's scope.

    Args:
        design: The design.
        cfg: The aggregation config.
        component_id: Comparison component per general; required for
            ``scope == "component"``.

    Returns:
        ``(n_entries,)`` densities, NaN for an undated battle.

    Raises:
        ValueError: If the scope is ``component`` and no component ids are given.
    """
    battle = _battle_of_entry(design)
    if cfg.scope == "global":
        return np.asarray(battle_density(design.year, cfg.window_years)[battle])
    if component_id is None:
        raise ValueError("scope 'component' needs the comparison component of each general")
    comp_of_entry = component_id[design.cmd_general]
    out = np.full(battle.shape, np.nan)
    for comp in np.unique(comp_of_entry):
        mask = comp_of_entry == comp
        battles = np.unique(battle[mask])
        density = battle_density(design.year[battles], cfg.window_years)
        out[mask] = density[np.searchsorted(battles, battle[mask])]
    return out


def entry_weights(
    design: ModelDesign,
    cfg: AggregationConfig,
    *,
    component_id: np.ndarray | None = None,
    battle_weights: Mapping[int, float] | None = None,
) -> np.ndarray:
    """The aggregation weight ``a_e`` of every commander entry.

    Args:
        design: The design.
        cfg: The aggregation config.
        component_id: Comparison component per general (``scope == "component"``).
        battle_weights: ``battle_id -> weight`` taken as the density weight
            instead of measuring it from ``design``, 1.0 for a battle absent
            from the mapping. A refit variant passes the baseline's weights so
            that it isolates its own effect and does not re-measure density.
            ``rule_single_scale`` is still applied from ``cfg``.

    Returns:
        ``(n_entries,)`` weights in ``(0, 1]``, aligned with ``design.cmd_side``.
    """
    n_entries = design.cmd_side.shape[0]
    if cfg.method == "none":
        weights = np.ones(n_entries)
    elif battle_weights is not None:
        lookup = np.array([battle_weights.get(int(b), 1.0) for b in design.battle_ids])
        weights = lookup[_battle_of_entry(design)]
    else:
        density = entry_density(design, cfg, component_id)
        weights = np.ones(n_entries)
        dated = ~np.isnan(density)
        weights[dated] = np.minimum(1.0, (cfg.density_ref / density[dated]) ** cfg.power)
    if cfg.rule_single_scale != 1.0:
        weights = np.where(
            design.cmd_method == RULE_SINGLE, weights * cfg.rule_single_scale, weights
        )
    return np.asarray(weights, dtype=float)


def battle_weight_map(design: ModelDesign, weights: np.ndarray) -> dict[int, float]:
    """Per-battle weights keyed by ``battle_id`` (mean over the battle's entries).

    Args:
        design: The design the weights belong to.
        weights: Per-entry weights, aligned with ``design.cmd_side``.

    Returns:
        ``battle_id -> weight``. Entries of one battle agree except under
        ``scope == "component"`` with a battle that spans components, where the
        mean is taken.
    """
    battle = _battle_of_entry(design)
    total = np.bincount(battle, weights=weights, minlength=design.n_battles)
    count = np.bincount(battle, minlength=design.n_battles)
    return {
        int(design.battle_ids[b]): float(total[b] / count[b])
        for b in range(design.n_battles)
        if count[b] > 0
    }


def aggregation_diagnostics(
    design: ModelDesign, cfg: AggregationConfig, weights: np.ndarray
) -> dict[str, Any]:
    """The weight distribution, for the run log and ``model_runs.diagnostics``.

    Args:
        design: The design.
        cfg: The aggregation config.
        weights: Per-entry weights from :func:`entry_weights`.

    Returns:
        A JSON-serialisable summary: config, min, median and share below 1 of
        the per-battle weights, the number of undated battles and the density
        percentiles (always global density, over dated battles, flagged by
        ``density_scope``).
    """
    battle_w = np.array(list(battle_weight_map(design, weights).values()))
    density = battle_density(design.year, cfg.window_years)
    dated = density[~np.isnan(density)]
    pct = (5, 25, 50, 75, 90, 95)
    return {
        "config": cfg.as_dict(),
        "density_scope": "global",
        "n_battles": design.n_battles,
        "n_undated": int(np.isnan(design.year).sum()),
        "weight_min": float(battle_w.min()) if battle_w.size else None,
        "weight_median": float(np.median(battle_w)) if battle_w.size else None,
        "share_below_one": float(np.mean(battle_w < 1.0)) if battle_w.size else None,
        "density_percentiles": (
            {f"p{p}": float(np.percentile(dated, p)) for p in pct} if dated.size else {}
        ),
    }


def lowest_weight_outside_densest(
    design: ModelDesign, weights: np.ndarray, component_id: np.ndarray, limit: int = 20
) -> list[dict[str, float | int]]:
    """Generals outside the largest component with the lowest mean entry weight.

    Args:
        design: The design.
        weights: Per-entry weights.
        component_id: Comparison component per general (0 is the largest).
        limit: How many to list.

    Returns:
        ``{general_id, component_id, mean_weight, n_entries}`` rows, lowest mean
        weight first, ties by general id.
    """
    total = np.bincount(design.cmd_general, weights=weights, minlength=design.n_generals)
    count = np.bincount(design.cmd_general, minlength=design.n_generals)
    rows = [
        {
            "general_id": int(design.general_ids[g]),
            "component_id": int(component_id[g]),
            "mean_weight": float(total[g] / count[g]),
            "n_entries": int(count[g]),
        }
        for g in range(design.n_generals)
        if count[g] > 0 and component_id[g] != 0
    ]
    rows.sort(key=lambda r: (r["mean_weight"], r["general_id"]))
    return rows[:limit]


def general_war_pairs(design: ModelDesign) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """The distinct (general, war) pairs of the commander entries.

    Args:
        design: The design.

    Returns:
        ``(pair_general, pair_war, entry_pair)``: general index and war id per
        pair (war id :data:`NO_WAR` for battles with no war), and the pair index
        of each entry. Pairs are sorted by general, then war.
    """
    war_of_entry = design.war_id[_battle_of_entry(design)]
    keys = np.stack([design.cmd_general, war_of_entry], axis=1)
    if keys.shape[0] == 0:
        empty = np.zeros(0, dtype=np.int64)
        return empty, empty, empty
    unique, inverse = np.unique(keys, axis=0, return_inverse=True)
    return unique[:, 0].astype(np.int64), unique[:, 1].astype(np.int64), inverse.ravel()


def within_war_ranks(
    pair_war: np.ndarray, pair_mean: np.ndarray, pair_draws: np.ndarray
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """Rank each (general, war) pair within its war, on means and on draws.

    The rank is 1 for the best weighted total. Pairs of :data:`NO_WAR` are
    unranked. The interval is the 5th to 95th percentile of the pair's rank
    drawn draw by draw within its war.

    Args:
        pair_war: War id per pair, ``(P,)``.
        pair_mean: Pooled mean weighted total per pair, ``(P,)``.
        pair_draws: Pooled draws per pair, ``(N, P)``.

    Returns:
        ``(rank, n_in_war, rank_lo, rank_hi)``, each ``(P,)``; the rank arrays
        hold 0 and ``n_in_war`` 0 for an unranked pair.
    """
    n_pairs = pair_war.shape[0]
    rank = np.zeros(n_pairs, dtype=np.int64)
    size = np.zeros(n_pairs, dtype=np.int64)
    lo = np.zeros(n_pairs)
    hi = np.zeros(n_pairs)
    for war in np.unique(pair_war):
        if war == NO_WAR:
            continue
        idx = np.flatnonzero(pair_war == war)
        order = np.argsort(-pair_mean[idx], kind="stable")
        rank[idx[order]] = np.arange(1, idx.size + 1)
        size[idx] = idx.size
        per_draw = np.argsort(np.argsort(-pair_draws[:, idx], axis=1, kind="stable"), axis=1) + 1
        lo[idx], hi[idx] = np.percentile(per_draw, _RANK_INTERVAL, axis=0)
    return rank, size, lo, hi
