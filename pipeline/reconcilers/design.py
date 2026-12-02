"""Turn reports into the index vectors and censoring partitions a fit needs.

Pure numpy. No database, no pymc, so this module is testable wherever the
package imports, and the one piece of arithmetic that is easy to get silently
wrong lives here alone rather than being spelled out again inside the model.

That piece is the censoring. ``troop_reports`` records a stated bound with
``is_upper_bound`` ("up to 5,000") and ``is_lower_bound`` ("at least 5,000"),
and ``pm.Censored`` is parameterised the other way round: it *clamps*, so an
observation sitting at ``lower`` contributes ``log CDF(lower)``, the mass of
everything at or below it. A source saying "up to X" is therefore expressed as
``lower=log X``, and "at least X" as ``upper=log X``.

Getting that backwards samples cleanly, reports rhat 1.00, and emits a
plausible ranking, so nothing downstream would catch it. The partitions are
consequently named for **what PyMC does with them** -- ``censor_lower_at``,
``censor_upper_at`` -- rather than for the flag that produced them, and the
translation happens once, here, under a test that pins the direction.

Two further decisions worth knowing before changing anything:

**The era covariate is centred, over the rows it applies to.** In a heavily ancient
corpus an uncentred ancient/modern indicator is a column of mostly ones, which
makes the era term a second intercept confounded with the corpus mean: the sampler funnels, or
every estimate shifts by a constant nobody can see. Centring costs nothing and
removes the failure. A corpus that is entirely ancient degenerates gracefully
to an identically zero column, which is the correct answer -- with no contrast
in the data there is nothing for an era term to estimate.

**A report with no readable era sits at the corpus average**, not at modern.
``era_flag`` returns None for an undated battle and that None becomes 0.0
after centring, meaning no evidence either way, rather than a positive claim
that the battle is recent.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any, Final

import numpy as np
import structlog

from pipeline.extractors.records import CASUALTY_TYPES, SCOPES
from pipeline.reconcilers.claims import (
    collapse_lineages,
    era_flag,
    merge_cross_regime_duplicates,
    merge_range_pairs,
)
from pipeline.reconcilers.records import (
    BOUND_KINDS,
    CLAIM_REGIMES,
    ReconcileCounts,
    Report,
    SourceKey,
)

__all__ = [
    "CASUALTY_TYPE_ORDER",
    "DEFAULT_MIN_BATTLES_PER_SOURCE_EFFECT",
    "ERA_BIN_LABELS",
    "SCOPE_ORDER",
    "UNDATED_ERA_BIN",
    "Design",
    "build_design",
    "era_bin",
]

logger = structlog.get_logger()

# 'engaged' is the reference level and must be index 0: the model pins its
# offset to exactly zero and builds the others as non-negative increments from
# it, which encodes the containment hierarchy (engaged within available within
# a theatre roster) instead of hoping the data discovers it.
SCOPE_ORDER: Final[tuple[str, ...]] = (
    "engaged",
    "available",
    "theatre_strength",
    "on_paper",
    "unknown",
)

# 'total' is the reference level for the same reason, and must be index 0.
CASUALTY_TYPE_ORDER: Final[tuple[str, ...]] = (
    "total",
    "killed",
    "wounded",
    "captured",
    "missing",
)

_TROOPS: Final[str] = "troops"
_UNLABELLED: Final[str] = "unlabelled"

# First astronomical year of the modern period. One constant for the three places
# that mean it: the 1800 era bin edge below, the level anchor (model.py) and the
# post-1800 recovery gates (recovery.py).
MODERN_FROM_YEAR: Final[int] = 1800

# Era bins of the troop side prior (P1), by the battle's astronomical year. The
# lower edges are the first year of the bin; the first bin is open below.
_ERA_BIN_EDGES: Final[tuple[int, ...]] = (500, 1500, MODERN_FROM_YEAR, 1900)
ERA_BIN_LABELS: Final[tuple[str, ...]] = (
    "before_500",
    "500_1499",
    "1500_1799",
    "1800_1899",
    "from_1900",
)
# An undated battle has no bin of its own. It takes this sixth index, which the
# model maps to a zero era effect rather than to a member of the zero-sum
# vector: no evidence about the period is not evidence that it is average.
UNDATED_ERA_BIN: Final[int] = len(ERA_BIN_LABELS)


def era_bin(year: int | None) -> int:
    """Era bin of a battle year.

    Args:
        year: ``battles.year_astronomical`` (astronomical numbering, so 331 BC is
            -330), or None for an undated battle.

    Returns:
        0 to 4 for the five bins in :data:`ERA_BIN_LABELS`, or
        :data:`UNDATED_ERA_BIN` for None.
    """
    if year is None:
        return UNDATED_ERA_BIN
    return int(sum(year >= edge for edge in _ERA_BIN_EDGES))


# A source key earns its own bias (u_source) and noise scale (sigma_source) only
# when it co-reports, in at least this many battles: another source key reports
# the same side and quantity there. A key alone on its sides is confounded with
# those sides' levels, so its bias is the side level under another name. The
# real corpus has 148 keys, every one a single battle's infobox, and a free
# per-key bias absorbed the whole between-side spread (tau_u 0.87, s0
# collapsing to 0.10), flattening every estimate to the same ~35k. Spanning
# many battles is not enough on its own: a key that is alone on every one of
# them is still the side levels under another name, so the count is of battles
# where something else reports the same side and can tell the two apart.
DEFAULT_MIN_BATTLES_PER_SOURCE_EFFECT: Final[int] = 3


@dataclass(frozen=True)
class Design:
    """Everything a fit needs about one quantity, as aligned arrays.

    Every per-observation array has length ``n_obs`` and is aligned with every
    other, so a model can index them together without re-deriving anything.

    Attributes:
        quantity: ``"troops"`` or ``"casualties"``.
        log_y: Natural log of each reported value.
        side_index: Row's side, as an index into ``side_ids``.
        source_index: Row's source *key*, as an index into ``source_keys``.
        source_has_own_effect: Per source key, whether it co-reports (another
            key reports the same side) in enough distinct battles to carry its
            own bias and noise terms. See
            :data:`DEFAULT_MIN_BATTLES_PER_SOURCE_EFFECT`.
        source_type_index: Row's source type, into ``source_types``.
        regime_index: Row's claim regime, into ``regimes``.
        level_index: Row's scope (troops) or casualty type (casualties), into
            ``levels``. Index 0 is the reference level in both cases.
        lineage_index: Row's claim lineage, into ``lineage_ids``. Reports
            repeating one claim share an index so they contribute roughly one
            observation's worth of precision between them rather than one
            each.
        era: The centred era covariate. Zero means "no information", which is
            what both an undated battle and a corpus with no era contrast
            should contribute.
        era_mean: The fraction of ancient reports among the dated unlabelled
            rows (the only rows the era term applies to), subtracted from
            those rows. Recorded so a run's anchoring is reconstructable.
        era_centre_rows: How many rows ``era_mean`` was computed over.
        noise_ancient: Per row, 1.0 where the battle is before the noise cutoff
            year (the wider observation-noise prior), else 0.0; None on a
            hand-built design, read as all zeros through :attr:`ancient_rows`.
        roundness: 0..1 per row; conventional figures get more observation
            variance because they are coarsened, not merely noisy.
        is_estimate: Whether the source hedged the figure.
        range_var: Extra log-scale variance of a row merged from a stated range,
            else 0.
        point_rows: Indices of rows observed exactly, with no stated bound.
        censor_lower_at: Indices whose latent value lies **below** the stated
            figure, from ``is_upper_bound``. Named for the ``pm.Censored``
            argument they populate; see the module docstring.
        censor_upper_at: Indices whose latent value lies **above** the stated
            figure, from ``is_lower_bound``.
        zero_rows: Casualty rows reporting exactly zero. Kept, because zero
            casualties is a fact rather than a missing value, and handled as a
            censoring rather than by shifting every other row's scale with a
            log1p.
        side_ids: Labels ``side_index`` points into.
        source_keys: Labels ``source_index`` points into.
        source_types: Labels ``source_type_index`` points into.
        regimes: Labels ``regime_index`` points into.
        levels: Labels ``level_index`` points into.
        lineage_ids: Labels ``lineage_index`` points into.
        side_battle_index: Per side, the position of its battle in ``battle_ids``
            (the troop side prior's shared battle effect); None on a hand-built
            design, read as one battle per side through :attr:`battle_of_side`.
        side_era_bin: Per side, the era bin of its battle (0 to 4, or
            :data:`UNDATED_ERA_BIN`); None reads as all undated through
            :attr:`era_bin_of_side`.
        battle_ids: Labels ``side_battle_index`` points into.
        row_year: Per row, the battle's astronomical year (NaN if undated); None
            reads as all NaN through :attr:`year_of_row`. The level anchor reads it.
        lone_branch: Per row, 1.0 where the figure is a promoted lone-branch
            figure (see :attr:`pipeline.reconcilers.records.Report.lone_branch`),
            else 0.0; None reads as all zeros through :attr:`lone_branch_rows`.
        bound_kind: Per row, the position of the row's
            :attr:`~pipeline.reconcilers.records.Report.bound_kind` in
            :data:`~pipeline.reconcilers.records.BOUND_KINDS`; only meaningful for
            bound rows. None reads as all ``stated`` through :attr:`bound_kind_rows`.
    """

    quantity: str
    log_y: np.ndarray
    side_index: np.ndarray
    source_index: np.ndarray
    source_has_own_effect: np.ndarray
    source_type_index: np.ndarray
    regime_index: np.ndarray
    level_index: np.ndarray
    lineage_index: np.ndarray
    era: np.ndarray
    era_mean: float
    roundness: np.ndarray
    is_estimate: np.ndarray
    range_var: np.ndarray
    point_rows: np.ndarray
    censor_lower_at: np.ndarray
    censor_upper_at: np.ndarray
    zero_rows: np.ndarray
    side_ids: tuple[int, ...]
    source_keys: tuple[SourceKey, ...]
    source_types: tuple[str, ...]
    regimes: tuple[str, ...]
    levels: tuple[str, ...]
    lineage_ids: tuple[int, ...]
    era_centre_rows: int = 0
    noise_ancient: np.ndarray | None = None
    side_battle_index: np.ndarray | None = None
    side_era_bin: np.ndarray | None = None
    battle_ids: tuple[int, ...] = ()
    row_year: np.ndarray | None = None
    lone_branch: np.ndarray | None = None
    bound_kind: np.ndarray | None = None

    @property
    def bound_kind_rows(self) -> np.ndarray:
        """Per row, the index into ``BOUND_KINDS``; all zero (``stated``) when unset."""
        if self.bound_kind is None:
            return np.zeros(self.n_obs, dtype=int)
        return self.bound_kind

    @property
    def lower_bound_kinds(self) -> tuple[str, ...]:
        """The kinds that have at least one "at least X" row, in ``BOUND_KINDS`` order.

        These are the labels of the per-kind ``lambda_lower`` parameter: a kind
        with no lower-bound row has nothing to identify it and gets none.
        """
        present = set(self.bound_kind_rows[self.censor_upper_at].tolist())
        return tuple(k for i, k in enumerate(BOUND_KINDS) if i in present)

    def bound_kind_index(self, rows: np.ndarray, kinds: tuple[str, ...]) -> np.ndarray:
        """Map bound rows to positions in a kind label list.

        Args:
            rows: Row indices (``censor_upper_at`` or ``censor_lower_at``).
            kinds: The labels to index into, e.g. :attr:`lower_bound_kinds`.

        Returns:
            For each row, the position of its kind in ``kinds``.

        Raises:
            ValueError: If a row's kind is not in ``kinds``.
        """
        labels = [BOUND_KINDS[i] for i in self.bound_kind_rows[rows].tolist()]
        missing = sorted(set(labels) - set(kinds))
        if missing:
            raise ValueError(f"bound kinds {missing} are not in {kinds}")
        return np.array([kinds.index(label) for label in labels], dtype=int)

    @property
    def lone_branch_rows(self) -> np.ndarray:
        """Per row, 1.0 for a promoted lone-branch troop figure, else 0.0.

        Always zero for casualties: the branch only exists for troop reports.
        """
        if self.lone_branch is None or self.quantity != "troops":
            return np.zeros(self.n_obs, dtype=float)
        return self.lone_branch

    @property
    def has_lone_branch(self) -> bool:
        """Whether any row is a promoted lone-branch figure (the model then has an offset)."""
        return bool(self.lone_branch_rows.any())

    @property
    def lone_branch_side_positions(self) -> np.ndarray:
        """Sorted side positions that carry a promoted lone-branch row (the offset's dims)."""
        flagged = self.lone_branch_rows > 0
        return np.unique(self.side_index[flagged]).astype(int)

    @property
    def lone_branch_offset_index(self) -> np.ndarray:
        """Per row, the position of its side in :attr:`lone_branch_side_positions`.

        Rows of a side that carries no promoted row read 0; they are multiplied by
        the zero flag wherever the index is used.
        """
        positions = self.lone_branch_side_positions
        if positions.size == 0:
            return np.zeros(self.n_obs, dtype=int)
        found = np.searchsorted(positions, self.side_index)
        return np.minimum(found, positions.size - 1).astype(int)

    @property
    def ancient_rows(self) -> np.ndarray:
        """Per row, 1.0 where the observation-noise prior uses the wider ancient scale.

        Unlike ``era`` this is the raw indicator: not centred and not limited to
        unlabelled rows, because the noise of a figure does not depend on whether
        its claim regime could be read. An undated battle is 0.0 (modern scale);
        see :func:`pipeline.reconcilers.claims.era_flag` for why undated is not
        read as ancient.
        """
        if self.noise_ancient is None:
            return np.zeros(self.n_obs, dtype=float)
        return self.noise_ancient

    @property
    def battle_of_side(self) -> np.ndarray:
        """Per side, its battle's position in :attr:`battle_labels`.

        A design built without battle information has one battle per side, which
        leaves the battle effect confounded with the side effect (both priors
        still apply) instead of failing.
        """
        if self.side_battle_index is None:
            return np.arange(self.n_sides, dtype=int)
        return self.side_battle_index

    @property
    def era_bin_of_side(self) -> np.ndarray:
        """Per side, its era bin; :data:`UNDATED_ERA_BIN` when none was recorded."""
        if self.side_era_bin is None:
            return np.full(self.n_sides, UNDATED_ERA_BIN, dtype=int)
        return self.side_era_bin

    @property
    def year_of_row(self) -> np.ndarray:
        """Per row, the battle's astronomical year as a float, NaN where undated."""
        if self.row_year is None:
            return np.full(self.n_obs, np.nan)
        return self.row_year

    @property
    def n_battles(self) -> int:
        """Number of distinct battles the sides belong to."""
        return int(self.battle_of_side.max()) + 1 if self.n_sides else 0

    @property
    def battle_labels(self) -> list[str]:
        """Coordinate labels of the battle dimension."""
        if self.battle_ids:
            return [str(b) for b in self.battle_ids]
        return [str(i) for i in range(self.n_battles)]

    @property
    def n_obs(self) -> int:
        """Number of observations in this design."""
        return int(self.log_y.shape[0])

    @property
    def n_sides(self) -> int:
        """Number of distinct sides."""
        return len(self.side_ids)

    @property
    def n_sources(self) -> int:
        """Number of distinct source keys."""
        return len(self.source_keys)

    @property
    def n_source_keys_own_effect(self) -> int:
        """Number of source keys given their own bias and noise terms."""
        return int(self.source_has_own_effect.sum())

    @property
    def n_source_keys_pooled(self) -> int:
        """Number of source keys that carry the source-type effect only."""
        return self.n_sources - self.n_source_keys_own_effect

    def coords(self) -> dict[str, list[str]]:
        """Render the coordinate labels for a PyMC model.

        Returns:
            A mapping of dimension name to label list, ready to pass as a
            model's ``coords``.
        """
        coords = {
            "side": [str(s) for s in self.side_ids],
            "source_key": [f"{k.source_type}|{k.url}" for k in self.source_keys],
            "source_type": list(self.source_types),
            "regime": list(self.regimes),
            "level": list(self.levels),
            "lineage": [str(x) for x in self.lineage_ids],
            "battle": self.battle_labels,
            "era_bin": list(ERA_BIN_LABELS),
            "lone_side": [str(self.side_ids[i]) for i in self.lone_branch_side_positions],
        }
        if self.censor_upper_at.size:
            coords["bound_kind"] = list(self.lower_bound_kinds)
        return coords


def _index_map(values: list[Any], order: tuple[str, ...] | None = None) -> dict[Any, int]:
    """Build a stable label-to-index mapping.

    Args:
        values: The labels appearing in the data.
        order: A fixed ordering to honour, for vocabularies whose index 0 is a
            reference level the model pins to zero.

    Returns:
        A mapping from label to index.
    """
    if order is not None:
        present = [v for v in order if v in set(values)]
        # The reference level must exist even when no row uses it, or index 0
        # silently becomes some other level and the pinned-to-zero offset
        # would apply to the wrong thing.
        if order[0] not in present:
            present = [order[0], *present]
        return {label: i for i, label in enumerate(present)}
    return {label: i for i, label in enumerate(sorted(set(values), key=str))}


def build_design(
    reports: list[Report],
    *,
    quantity: str,
    ancient_cutoff_year: int,
    counts: ReconcileCounts | None = None,
    min_battles_per_source_effect: int = DEFAULT_MIN_BATTLES_PER_SOURCE_EFFECT,
    merge_ranges: bool = True,
    noise_cutoff_year: int | None = None,
) -> Design:
    """Assemble the aligned arrays for one quantity's model.

    Args:
        reports: Usable reports, already filtered and lineage-assigned by
            :mod:`pipeline.reconcilers.load`.
        quantity: ``"troops"`` or ``"casualties"``; selects which reports are
            used and whether the level vocabulary is scope or casualty type.
        ancient_cutoff_year: Astronomical year below which a battle counts as
            ancient, for the era fallback.
        counts: Optional counters to accumulate censoring tallies into.
        min_battles_per_source_effect: A source key co-reporting in fewer
            distinct battles than this is pooled; see
            :data:`DEFAULT_MIN_BATTLES_PER_SOURCE_EFFECT`.
        merge_ranges: Whether a lower-bound and an upper-bound row of one stated
            range become one point row; see
            :func:`pipeline.reconcilers.claims.merge_range_pairs`. Off only to
            show what the pairs do to the fit.
        noise_cutoff_year: Astronomical year below which a row takes the wider
            ancient observation-noise prior. Defaults to ``ancient_cutoff_year``,
            the stage's one existing notion of "ancient".

    Returns:
        The design.

    Raises:
        ValueError: If no report matches the quantity. An empty design would
            otherwise produce a model with no observations, which samples its
            priors and reports clean convergence on no evidence.
    """
    # Copies of one claim enter once; see collapse_lineages for why the
    # model no longer carries a lineage effect instead. The cross-regime merge
    # runs first so an unlabelled restatement of an attributed figure is
    # never read as an independent, faithful report.
    quantity_reports = [r for r in reports if r.quantity == quantity]
    rows = collapse_lineages(merge_cross_regime_duplicates(quantity_reports))
    # Range pairs merge after the lineage collapse: a Wikidata or DBpedia point
    # copying the upper bound shares a lineage with that bound's row, so merging
    # first would drop the bound and leave the copy counted as an independent
    # point.
    n_ranges = n_degenerate = 0
    if merge_ranges:
        rows, n_ranges, n_degenerate = merge_range_pairs(rows)
    if not rows:
        raise ValueError(
            f"No usable {quantity} reports. Fitting would sample the priors and "
            "report clean convergence on no evidence."
        )

    is_troops = quantity == _TROOPS
    level_order = SCOPE_ORDER if is_troops else CASUALTY_TYPE_ORDER

    def level_of(report: Report) -> str:
        return report.scope if is_troops else report.casualty_type

    side_ix = _index_map([r.side_id for r in rows])
    key_ix = _index_map([f"{r.source_key.source_type}|{r.source_key.url}" for r in rows])
    type_ix = _index_map([r.source_type for r in rows])
    regime_ix = _index_map([r.claim_regime for r in rows], order=CLAIM_REGIMES)
    level_ix = _index_map([level_of(r) for r in rows], order=level_order)
    lineage_ix = _index_map([r.lineage_id for r in rows])

    label_of_row = [f"{r.source_key.source_type}|{r.source_key.url}" for r in rows]
    keys_on_side: dict[int, set[str]] = {}
    for r, label in zip(rows, label_of_row, strict=True):
        keys_on_side.setdefault(r.side_id, set()).add(label)
    co_reported_battles: dict[str, set[int]] = {}
    for r, label in zip(rows, label_of_row, strict=True):
        if len(keys_on_side[r.side_id]) >= 2:
            co_reported_battles.setdefault(label, set()).add(r.battle_id)
    source_has_own_effect = np.array(
        [
            len(co_reported_battles.get(label, ())) >= min_battles_per_source_effect
            for label in sorted(key_ix, key=lambda k: key_ix[k])
        ],
        dtype=bool,
    )

    # A casualty report of exactly zero is meaningful and is kept. It cannot be
    # logged, so it is held out as a censoring at log(1): "one casualty or
    # fewer". The alternative, log1p on every row, would shift the scale of
    # every other observation to accommodate a handful.
    raw = np.array([r.reported_value for r in rows], dtype=float)
    zero_mask = raw <= 0.0
    log_y = np.log(np.where(zero_mask, 1.0, raw))

    era_values: list[float] = []
    for report in rows:
        flag = era_flag(report.year_astronomical, ancient_cutoff_year)
        era_values.append(np.nan if flag is None else flag)
    era_raw = np.array(era_values, dtype=float)
    noise_cutoff = ancient_cutoff_year if noise_cutoff_year is None else noise_cutoff_year
    noise_ancient = np.array(
        [
            0.0
            if r.year_astronomical is None
            else float(era_flag(r.year_astronomical, noise_cutoff) or 0.0)
            for r in rows
        ],
        dtype=float,
    )
    # The era term only ever applies to unlabelled rows (model.py gates it so),
    # so the centre is taken over those rows. Centring over every dated row
    # left the applied column with a non-zero mean whenever labelled and
    # unlabelled rows differed in era, which re-introduced the confounding with
    # the intercept that centring exists to remove. Rows outside the term are
    # zeroed so the stored column is exactly what the model uses.
    unlabelled = np.array([r.claim_regime == _UNLABELLED for r in rows], dtype=bool)
    known = ~np.isnan(era_raw) & unlabelled
    if quantity == _TROOPS:
        # The level anchor (model.level_anchor_mask) removes the era term from
        # unlabelled troop rows dated MODERN_FROM_YEAR or later, so they must not
        # pull the centre of the rows that keep it.
        years = np.array(
            [np.nan if r.year_astronomical is None else r.year_astronomical for r in rows],
            dtype=float,
        )
        known &= ~(years >= MODERN_FROM_YEAR)
    era_mean = float(era_raw[known].mean()) if bool(known.any()) else 0.0
    era = np.where(known, era_raw - era_mean, 0.0)
    era_centre_rows = int(known.sum())

    upper_flag = np.array([r.is_upper_bound for r in rows], dtype=bool)
    lower_flag = np.array([r.is_lower_bound for r in rows], dtype=bool)
    # A row asserting both bounds is asserting an interval whose ends it does
    # not distinguish, which is not a censoring this model can express.
    # Treated as a point observation and counted, so the compromise is visible
    # in the diagnostics rather than buried.
    both = upper_flag & lower_flag
    censor_lower = upper_flag & ~both & ~zero_mask
    censor_upper = lower_flag & ~both & ~zero_mask
    point = ~censor_lower & ~censor_upper & ~zero_mask

    if counts is not None:
        # Counted by the flag that produced them, not by the PyMC argument, so
        # the diagnostics read the way a historian would expect.
        counts.censored_upper += int(censor_lower.sum())
        counts.censored_lower += int(censor_upper.sum())
        counts.both_bounds += int(both.sum())
        for r, is_bound in zip(rows, censor_lower | censor_upper, strict=True):
            if is_bound:
                if r.bound_kind == "derived_partial":
                    counts.bound_derived_partial += 1
                else:
                    counts.bound_stated += 1
        counts.ranges_merged += n_ranges
        counts.ranges_degenerate += n_degenerate

    battle_ix = _index_map([r.battle_id for r in rows])
    battle_of_side_id: dict[int, int] = {}
    year_of_side_id: dict[int, int | None] = {}
    for r in rows:
        battle_of_side_id.setdefault(r.side_id, battle_ix[r.battle_id])
        year_of_side_id.setdefault(r.side_id, r.year_astronomical)
    side_order = sorted(side_ix, key=lambda k: side_ix[k])

    design = Design(
        quantity=quantity,
        log_y=log_y,
        side_index=np.array([side_ix[r.side_id] for r in rows], dtype=int),
        source_index=np.array(
            [key_ix[f"{r.source_key.source_type}|{r.source_key.url}"] for r in rows], dtype=int
        ),
        source_has_own_effect=source_has_own_effect,
        source_type_index=np.array([type_ix[r.source_type] for r in rows], dtype=int),
        regime_index=np.array([regime_ix[r.claim_regime] for r in rows], dtype=int),
        level_index=np.array([level_ix[level_of(r)] for r in rows], dtype=int),
        lineage_index=np.array([lineage_ix[r.lineage_id] for r in rows], dtype=int),
        era=era,
        era_mean=era_mean,
        roundness=np.array([r.roundness for r in rows], dtype=float),
        is_estimate=np.array([r.is_estimate for r in rows], dtype=bool),
        range_var=np.array([r.range_var for r in rows], dtype=float),
        point_rows=np.flatnonzero(point),
        censor_lower_at=np.flatnonzero(censor_lower),
        censor_upper_at=np.flatnonzero(censor_upper),
        zero_rows=np.flatnonzero(zero_mask),
        side_ids=tuple(sorted(side_ix, key=lambda k: side_ix[k])),
        source_keys=tuple(
            SourceKey(*str(label).split("|", 1))
            for label in sorted(key_ix, key=lambda k: key_ix[k])
        ),
        source_types=tuple(str(x) for x in sorted(type_ix, key=lambda k: type_ix[k])),
        regimes=tuple(str(x) for x in sorted(regime_ix, key=lambda k: regime_ix[k])),
        levels=tuple(str(x) for x in sorted(level_ix, key=lambda k: level_ix[k])),
        lineage_ids=tuple(sorted(lineage_ix, key=lambda k: lineage_ix[k])),
        era_centre_rows=era_centre_rows,
        noise_ancient=noise_ancient,
        side_battle_index=np.array([battle_of_side_id[s] for s in side_order], dtype=int),
        side_era_bin=np.array([era_bin(year_of_side_id[s]) for s in side_order], dtype=int),
        battle_ids=tuple(sorted(battle_ix, key=lambda k: battle_ix[k])),
        row_year=np.array(
            [np.nan if r.year_astronomical is None else float(r.year_astronomical) for r in rows],
            dtype=float,
        ),
        lone_branch=np.array([r.lone_branch for r in rows], dtype=float),
        bound_kind=np.array([BOUND_KINDS.index(r.bound_kind) for r in rows], dtype=int),
    )

    logger.info(
        "reconcile_design_built",
        quantity=quantity,
        n_obs=design.n_obs,
        n_sides=design.n_sides,
        n_sources=design.n_sources,
        n_source_keys_own_effect=design.n_source_keys_own_effect,
        n_lineages=len(design.lineage_ids),
        era_mean=round(era_mean, 4),
        era_centre_rows=era_centre_rows,
        censor_lower_at=int(censor_lower.sum()),
        censor_upper_at=int(censor_upper.sum()),
        both_bounds=int(both.sum()),
        ranges_merged=n_ranges,
        ranges_degenerate=n_degenerate,
        zero_rows=int(zero_mask.sum()),
    )
    return design


def vocabularies_agree() -> bool:
    """Check the level orderings are subsets of the extractor's vocabularies.

    ``SCOPE_ORDER`` and ``CASUALTY_TYPE_ORDER`` fix an ordering the model
    depends on, so they are written out here rather than imported. That makes
    them able to drift from the vocabularies the extract stage actually
    writes, which is what this checks; a unit test calls it.

    Returns:
        True when both orderings are subsets of their source vocabulary.
    """
    return set(SCOPE_ORDER) <= set(SCOPES) and set(CASUALTY_TYPE_ORDER) <= set(CASUALTY_TYPES)
