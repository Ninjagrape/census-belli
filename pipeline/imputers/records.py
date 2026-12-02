"""Plain records shared across the impute stage.

No numpy-heavy logic and no database access lives here: these are the shapes
the loader produces, the likelihood step refines and the model consumes.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Final

import numpy as np

__all__ = [
    "BOUND_MODES",
    "POOLED_KIND",
    "SCALES",
    "UNKNOWN",
    "BattleLikelihood",
    "BoundModel",
    "BoundRows",
    "ImputeCounts",
    "SideRow",
]

SCALES: Final[tuple[str, ...]] = ("neutral", "published")

# Label of the single "at least" excess when the neutral fit did not split it by
# bound kind (a version-1 file, or ``bound_excess_by_kind: false``).
POOLED_KIND: Final[str] = "pooled"

# ``bound_likelihood_in_impute``: reconcile's soft bound, hard censoring (the
# sensitivity variant), or ignore the bounds as impute did before.
BOUND_MODES: Final[tuple[str, ...]] = ("exgaussian", "censored", "off")

# One spelling for "no value" in every categorical block, so a missing outcome
# and a missing battle type are the same level name across the model.
UNKNOWN: Final[str] = "unknown"


@dataclass(frozen=True)
class SideRow:
    """One in-scope side with every covariate the model reads.

    Attributes:
        side_id: ``battle_sides.side_id``.
        battle_id: ``battle_sides.battle_id``.
        year: ``battles.year_astronomical`` (BC is negative), or None when
            the battle is undated.
        outcome: ``outcome_level`` text, or None.
        battle_type: ``battle_type`` text, or None.
        is_defender: Whether the side defended, or None when unknown.
        polity_key: Wikidata id of the polity, else its string, else
            ``'unknown'``.
        commander_key: The primary commander's key, or ``'unknown'``.
        mnar: Whether this side's troop row in ``missing_data_log`` is
            classified ``mnar``.
        published: ``(estimate, lo, hi)`` from ``battle_sides`` on the
            exp scale, or None when reconcile wrote nothing. Only the
            published scale reads this.
    """

    side_id: int
    battle_id: int
    year: int | None
    outcome: str | None
    battle_type: str | None
    is_defender: bool | None
    polity_key: str
    commander_key: str
    mnar: bool = False
    published: tuple[float, float | None, float | None] | None = None


@dataclass(frozen=True)
class BoundRows:
    """One battle's bound rows ("at least X" / "up to X") on sides without a point row.

    Each row is a Gaussian pseudo-observation of its side's latent log troops
    ``y_s`` at ``z + direction * e`` with sd ``sd``, where ``e >= 0`` is the
    row's excess (exponential with mean ``nu``, or flat for hard censoring) and
    ``z = log X - c`` with ``c`` the row's offset at reconcile's posterior.

    Attributes:
        side_ids: The side each row bounds (a side may carry several rows).
        z: ``log X - c_mean`` per row.
        z_loading: ``(r, p)`` response of ``z`` to the shared reconcile
            parameters (minus the exported ``c`` loadings), or None.
        direction: ``+1`` for "at least" (``y_s = z + e + noise``), ``-1`` for
            "up to" (``y_s = z - e + noise``).
        sd: Per-row noise sd (reconcile's bound sd, ``likelihood_family: normal``).
        ref_lo: Reconcile's ``mu_side`` 5% quantile of the row's side (NaN if
            unknown), for the report-only diagnostics.
        ref_hi: Its 95% quantile.
        local: Position of each row's side within the battle block's rows; set
            by ``build_design``.
        kind: ``(r,)`` column of the run's "at least" excess (``BoundModel``) each
            "at least" row uses; None reads as all zeros. "Up to" rows ignore it.
        kind_names: Labels of those columns, for the per-kind diagnostics.
    """

    side_ids: tuple[int, ...]
    z: np.ndarray
    z_loading: np.ndarray | None
    direction: np.ndarray
    sd: np.ndarray
    ref_lo: np.ndarray
    ref_hi: np.ndarray
    local: np.ndarray | None = None
    kind: np.ndarray | None = None
    kind_names: tuple[str, ...] = (POOLED_KIND,)

    @property
    def n_rows(self) -> int:
        """Number of bound rows."""
        return int(len(self.side_ids))

    @property
    def kind_rows(self) -> np.ndarray:
        """Per row, the excess column it uses (all zero when ``kind`` is unset)."""
        if self.kind is None:
            return np.zeros(self.n_rows, dtype=np.int64)
        return self.kind

    @property
    def kind_labels(self) -> tuple[str, ...]:
        """Per row, the label of the excess column it uses."""
        return tuple(self.kind_names[int(k)] for k in self.kind_rows)


def _finite_mean(values: np.ndarray) -> float:
    """Mean of the finite entries, NaN when there are none (a direction with no rows)."""
    finite = values[np.isfinite(values)]
    return float(finite.mean()) if finite.size else float("nan")


@dataclass(frozen=True)
class BoundModel:
    """Run-level bound settings: the excess means, row-aligned with reconcile's draws.

    ``nu`` is the exponential's mean in log units (PyMC ``ExGaussian`` ``nu``),
    not a rate.

    Attributes:
        mode: ``'exgaussian'`` or ``'censored'`` (``off`` builds no model).
        nu_up_to: ``(n_draws,)`` mean excess of "up to" rows, per reconcile draw.
        nu_at_least: ``(n_draws, n_kinds)`` mean excess of "at least" rows, one
            column per bound kind. A 1-D array is read as one kind. Axis 0 is
            the reconcile draw axis, so one index gives a joint draw across kinds.
        kind_names: Labels of the ``nu_at_least`` columns.
    """

    mode: str
    nu_up_to: np.ndarray
    nu_at_least: np.ndarray
    kind_names: tuple[str, ...] = (POOLED_KIND,)

    def __post_init__(self) -> None:
        """Read a 1-D ``nu_at_least`` as a single kind; check the kind labels fit."""
        at_least = np.asarray(self.nu_at_least, dtype=np.float64)
        if at_least.ndim == 1:
            at_least = at_least[:, None]
        if at_least.ndim != 2 or at_least.shape[1] != len(self.kind_names):
            raise ValueError(
                f"nu_at_least has shape {at_least.shape} but there are "
                f"{len(self.kind_names)} kind names {self.kind_names}"
            )
        if at_least.shape[0] != len(self.nu_up_to):
            raise ValueError("nu_up_to and nu_at_least must share the reconcile draw axis")
        object.__setattr__(self, "nu_at_least", at_least)

    def pick(self, draw: int | None) -> tuple[float, np.ndarray]:
        """The ``(up_to, at_least_by_kind)`` excess means for one round.

        Args:
            draw: The reconcile draw the round uses, or None to take the
                posterior mean (shared error not propagated). One draw index
                serves every kind, keeping their joint posterior.

        Returns:
            ``(inf, array of inf)`` for hard censoring, which is a flat excess.
            ``at_least_by_kind`` has one entry per kind.
        """
        n_kinds = len(self.kind_names)
        if self.mode == "censored":
            return (np.inf, np.full(n_kinds, np.inf))
        if draw is None:
            return (
                _finite_mean(self.nu_up_to),
                np.array([_finite_mean(self.nu_at_least[:, k]) for k in range(n_kinds)]),
            )
        return (float(self.nu_up_to[draw]), np.array(self.nu_at_least[draw], dtype=np.float64))


@dataclass(frozen=True)
class BattleLikelihood:
    """What reconcile says about the observed sides of one battle.

    The measurement model is ``m_lik ~ N(y_obs, inv(precision))``: ``y_obs``
    is the latent log troop count and ``precision`` the likelihood's
    precision. On the neutral scale both come straight from reconcile's exported
    per-side likelihood (point rows only, Fisher precision), so ``precision`` is
    diagonal.

    Attributes:
        battle_id: The battle.
        side_ids: Observed sides, in the row/column order of the arrays.
        m_lik: Likelihood mean per side, log scale, shape ``(k,)``.
        precision: Likelihood precision, shape ``(k, k)``, positive definite.
        method: ``'reconcile'`` (neutral scale) or ``'published'``.
        shift_loading: ``(k, p)`` response of ``m_lik`` to the ``p`` shared
            reconcile parameters, or None when the shared error is not
            propagated. A round that draws theta shifts ``m_lik`` by this
            times the centred theta.
        bounds: Bound rows on this battle's sides that have no point row, or
            None. A battle with only bound and missing sides has empty
            ``side_ids`` and still carries its bounds.
    """

    battle_id: int
    side_ids: tuple[int, ...]
    m_lik: np.ndarray
    precision: np.ndarray
    method: str
    shift_loading: np.ndarray | None = None
    bounds: BoundRows | None = None


@dataclass
class ImputeCounts:
    """Counters for one stage invocation, logged at the end."""

    sides_in_scope: int = 0
    sides_observed: int = 0
    sides_imputed: int = 0
    sides_missing_bound_only: int = 0
    sides_bound_conditioned: int = 0
    sides_missing_no_reports: int = 0
    sides_missing_other: int = 0
    sides_stale_in_draws: int = 0
    log_rows_retired: int = 0
    log_rows_updated: int = 0
    log_rows_inserted: int = 0
    extra: dict[str, int] = field(default_factory=dict)

    def as_dict(self) -> dict[str, int]:
        """Render the counters for a structlog call.

        Returns:
            A flat mapping of counter name to value.
        """
        return {
            "sides_in_scope": self.sides_in_scope,
            "sides_observed": self.sides_observed,
            "sides_imputed": self.sides_imputed,
            "sides_missing_bound_only": self.sides_missing_bound_only,
            "sides_bound_conditioned": self.sides_bound_conditioned,
            "sides_missing_no_reports": self.sides_missing_no_reports,
            "sides_missing_other": self.sides_missing_other,
            "sides_stale_in_draws": self.sides_stale_in_draws,
            "log_rows_retired": self.log_rows_retired,
            "log_rows_updated": self.log_rows_updated,
            "log_rows_inserted": self.log_rows_inserted,
            **self.extra,
        }
