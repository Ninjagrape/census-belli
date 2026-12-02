"""Conditioning a battle's draw on its bound rows ("at least X" / "up to X").

Reconcile models a bound as a noisy report plus a one-sided excess
(``ExGaussian``): "at least X" is ``log X = eta - e + noise`` and "up to X" is
``log X = eta + e + noise``, with ``e`` exponential with mean ``nu``. With
``z = log X - c`` (``c`` the row's offset) and ``d = +1`` for "at least",
``-1`` for "up to", that is a Gaussian pseudo-observation of the side's latent
log troops ``y_s`` at ``z + d e`` with sd ``s``.

## Exact draw by data augmentation

Given the battle's Gaussian ``y ~ N(m, V)`` (prior and point likelihoods
already combined) and the ``r`` bound rows, the joint density of the excess
vector ``e`` and ``y`` is ``prod Exp(e_r; nu_r) * N(y; m, V) * N(z + D e; H y, S)``.
Integrating ``y`` out, with ``C = H V H' + S`` and ``a = H m - z``::

    e | data  ~  N(D a - D C D / nu,  D C D)   truncated to e > 0

a joint truncated multivariate normal, the product of one Gaussian and the
exponential's linear log density. Given ``e`` the battle is the usual
conditional Gaussian with the pseudo-observations ``z + D e`` added. Sequential
per-row conditioning is **not** exact: it drops the dependence of a later row
on the earlier ``e`` through the shared ``V``. For ``r = 1`` the truncated normal
is a closed form. For ``r >= 2`` the target is ``exp(-b'e - e'Qe / 2)`` on
``e > 0`` with ``Q = (D C D)^-1`` and ``b = -Q mean``. With a small ``nu`` the
mean is far below zero, so rejection from the untruncated normal almost never
accepts (about 1e-9 at the fitted ``nu`` of 0.07 for a floor); the first sampler
instead proposes independent exponentials with rates ``b`` and accepts with
probability ``exp(-e'Qe / 2) <= 1``, which is exact and accepts almost always in
that regime. A battle with a non-positive ``b`` entry (the mean is not far below
zero) takes rejection from the untruncated normal, as the design says, and a
Gibbs fallback catches whatever is left. A mixed-tilt battle (some ``b`` entry
non-positive, e.g. a ceiling whose prior sits about a log unit or more below
the figure, with ``k >= 2``) goes to Gibbs for every candidate; the draws are
accurate, so the diagnostics count such battles, not just candidates. Hard censoring is
``nu = inf`` (a flat excess), which makes the same code the sensitivity variant.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any

import numpy as np
import structlog
from scipy.special import log_ndtr
from scipy.stats import truncnorm

from pipeline.imputers.records import BoundRows

__all__ = [
    "BoundDiagnostics",
    "BoundRound",
    "SamplerCounts",
    "condition_on_bounds",
    "excess_inverse_means",
    "row_excess_means",
    "model_wrong_side_probability",
    "truncated_orthant_mvn",
]

logger = structlog.get_logger()

# Attempts per candidate at each exact sampler before the Gibbs fallback. A
# battle whose acceptance rate is under about 1 in 200 is handed on.
_EXPONENTIAL_ROUNDS = 200
_REJECTION_ROUNDS = 200
_GIBBS_SWEEPS = 200
# A coordinate this close to the orthant boundary is nudged inside for the Gibbs start.
_GIBBS_START_FLOOR = 1e-3


@dataclass(frozen=True)
class SamplerCounts:
    """Candidates one truncated-MVN call drew with each exact or fallback sampler.

    Attributes:
        truncnorm: Candidates of a single-row battle (closed-form truncated normal).
        exponential: Candidates drawn by exponential-envelope rejection.
        untruncated: Candidates drawn by rejection from the untruncated normal.
        gibbs: Candidates that reached the Gibbs sweeps.
    """

    truncnorm: int = 0
    exponential: int = 0
    untruncated: int = 0
    gibbs: int = 0


@dataclass
class BoundDiagnostics:
    """Report-only counters on the bound conditioning, by direction (+1 / -1).

    Attributes:
        sampler_candidates: Run totals of candidates per sampler (``SamplerCounts`` fields).
        gibbs_battle_rounds: Battle-rounds in which any candidate reached Gibbs.
        gibbs_battle_keys: Distinct battles (by side ids) that ever reached Gibbs.
        e_draws: Excess draws made by the plain conditional draws, by direction.
        n_rows: Bound-row draws compared to the bound, by direction.
        wrong_side: Of those, draws on the wrong side of ``z``.
        outside_reference: Draws beyond reconcile's q05 ("at least") or q95 ("up to").
        expected_wrong_side: Sum of the model-implied ``P(e < n)`` over those rows.
        n_arm_rows: Loader-excluded arm-level rows (not available to impute; None).
        by_kind: "At least" rows only, per bound kind label: ``n_rows``,
            ``wrong_side``, ``outside_reference`` and the plain-draw ``e_draws``.
            Report-only; the gates read the pooled direction counts above.
    """

    sampler_candidates: dict[str, int] = field(
        default_factory=lambda: {"truncnorm": 0, "exponential": 0, "untruncated": 0, "gibbs": 0}
    )
    gibbs_battle_rounds: int = 0
    gibbs_battle_keys: set[tuple[int, ...]] = field(default_factory=set)
    _round_gibbs: dict[tuple[int, ...], int] = field(default_factory=dict)
    e_draws: dict[int, list[float]] = field(default_factory=lambda: {1: [], -1: []})
    n_rows: dict[int, int] = field(default_factory=lambda: {1: 0, -1: 0})
    wrong_side: dict[int, int] = field(default_factory=lambda: {1: 0, -1: 0})
    outside_reference: dict[int, int] = field(default_factory=lambda: {1: 0, -1: 0})
    expected_wrong_side: dict[int, float] = field(default_factory=lambda: {1: 0.0, -1: 0.0})
    by_kind: dict[str, dict[str, Any]] = field(default_factory=dict)

    def _kind_bucket(self, label: str) -> dict[str, Any]:
        """The per-kind counters for one label, created on first use."""
        return self.by_kind.setdefault(
            label,
            {"n_rows": 0, "wrong_side": 0, "outside_reference": 0, "expected": 0.0, "e_draws": []},
        )

    def record_sampler(self, key: tuple[int, ...], counts: SamplerCounts) -> None:
        """Add one battle's sampler counts to the current round (see :meth:`flush_round`)."""
        for name in self.sampler_candidates:
            self.sampler_candidates[name] += getattr(counts, name)
        if counts.gibbs:
            self._round_gibbs[key] = self._round_gibbs.get(key, 0) + counts.gibbs

    def flush_round(self) -> None:
        """Close a round: count its Gibbs battles and log one aggregate warning."""
        if not self._round_gibbs:
            return
        self.gibbs_battle_rounds += len(self._round_gibbs)
        self.gibbs_battle_keys.update(self._round_gibbs)
        logger.warning(
            "impute_bound_mvn_gibbs",
            battles=len(self._round_gibbs),
            candidates=sum(self._round_gibbs.values()),
        )
        self._round_gibbs = {}

    def record_excess(
        self,
        direction: np.ndarray,
        e: np.ndarray,
        kind_labels: tuple[str, ...] | None = None,
    ) -> None:
        """Keep the excess draws of one battle (``e`` is ``(m, r)``; only row 0 is kept).

        Args:
            direction: ``(r,)`` row directions.
            e: ``(m, r)`` excess draws.
            kind_labels: ``(r,)`` the bound-kind label of each row, to also keep
                the "at least" draws per kind.
        """
        for sign in (1, -1):
            self.e_draws[sign].extend(float(v) for v in e[0][direction == sign])
        if kind_labels is not None:
            for j, d in enumerate(direction):
                if d > 0:
                    self._kind_bucket(kind_labels[j])["e_draws"].append(float(e[0][j]))

    def record_values(
        self,
        rows: BoundRows,
        y: np.ndarray,
        z: np.ndarray,
        nu: tuple[float, float | np.ndarray],
    ) -> None:
        """Compare one battle's final draw with its bound rows.

        Args:
            rows: The battle's bound rows.
            y: The drawn log troops of each row's side, ``(r,)``.
            z: The rows' ``z`` including this round's reconcile shift, ``(r,)``.
            nu: This round's ``(up_to, at_least)`` excess means; ``at_least`` is one
                value per bound kind.
        """
        row_nu = row_excess_means(rows, nu)
        for j, d in enumerate(rows.direction):
            sign = int(d)
            self.n_rows[sign] += 1
            if sign * (y[j] - z[j]) < 0:
                self.wrong_side[sign] += 1
            ref = rows.ref_lo[j] if sign > 0 else rows.ref_hi[j]
            if np.isfinite(ref) and sign * (y[j] - ref) < 0:
                self.outside_reference[sign] += 1
            expected = model_wrong_side_probability(float(rows.sd[j]), float(row_nu[j]))
            self.expected_wrong_side[sign] += expected
            if sign > 0:
                bucket = self._kind_bucket(rows.kind_names[int(rows.kind_rows[j])])
                bucket["n_rows"] += 1
                bucket["expected"] += expected
                if y[j] - z[j] < 0:
                    bucket["wrong_side"] += 1
                if np.isfinite(rows.ref_lo[j]) and y[j] < rows.ref_lo[j]:
                    bucket["outside_reference"] += 1

    def summary(self) -> dict[str, Any]:
        """A JSON-serialisable summary, per direction (``at_least`` / ``up_to``)."""
        names = {1: "at_least", -1: "up_to"}
        out: dict[str, Any] = {
            "gibbs_battles": len(self.gibbs_battle_keys),
            "gibbs_battle_rounds": self.gibbs_battle_rounds,
            "gibbs_candidates": self.sampler_candidates["gibbs"],
            "exponential_rejection_candidates": self.sampler_candidates["exponential"],
            "untruncated_rejection_candidates": self.sampler_candidates["untruncated"],
            "truncnorm_candidates": self.sampler_candidates["truncnorm"],
            "arm_row_count": None,
            "arm_row_note": "loader-excluded arm-level rows are not exported to impute",
            "median_excess_basis": "plain conditional draws, before any outcome acceptance",
        }
        for sign, name in names.items():
            n = self.n_rows[sign]
            e = self.e_draws[sign]
            out[name] = {
                "n_row_draws": n,
                "wrong_side_share": self.wrong_side[sign] / n if n else None,
                "model_implied_wrong_side_share": self.expected_wrong_side[sign] / n if n else None,
                "median_excess": float(np.median(e)) if e else None,
                "share_outside_reconcile_interval": self.outside_reference[sign] / n if n else None,
            }
        out["at_least_by_kind"] = {
            label: {
                "n_row_draws": b["n_rows"],
                "wrong_side_share": b["wrong_side"] / b["n_rows"] if b["n_rows"] else None,
                "model_implied_wrong_side_share": (
                    b["expected"] / b["n_rows"] if b["n_rows"] else None
                ),
                "median_excess": float(np.median(b["e_draws"])) if b["e_draws"] else None,
                "share_outside_reconcile_interval": (
                    b["outside_reference"] / b["n_rows"] if b["n_rows"] else None
                ),
            }
            for label, b in self.by_kind.items()
        }
        return out


@dataclass(frozen=True)
class BoundRound:
    """What one round needs, beyond the plain draw, to condition on bound rows.

    Attributes:
        nu: ``(up_to, at_least)`` mean excesses (``inf`` for hard censoring);
            ``at_least`` is one value per bound kind (a scalar is one kind).
        unseen: Per side, the fresh prior draw of an unseen polity or commander
            effect already inside ``means``; subtracted and integrated instead
            for a bound battle.
        tau_p: This draw's polity sd (0 when the block is inactive).
        tau_c: This draw's commander sd.
        diagnostics: Collector, or None.
    """

    nu: tuple[float, float | np.ndarray]
    unseen: np.ndarray
    tau_p: float
    tau_c: float
    diagnostics: BoundDiagnostics | None = None


def model_wrong_side_probability(sd: float, nu: float) -> float:
    """Model-implied ``P(e < n)``: a bound row's report lands on the wrong side of its figure.

    For "at least", the report's latent value is below the figure when the noise
    outweighs the excess, ``P(e + noise < 0)``: the ``ExGaussian`` CDF at zero,
    ``0.5 - exp(sd^2 / (2 nu^2)) Phi(-sd / nu)``.

    Args:
        sd: The row's noise sd.
        nu: The excess mean (``inf`` for a flat excess, where it is 0).

    Returns:
        The probability.
    """
    if not np.isfinite(nu):
        return 0.0
    ratio = sd / nu
    return float(0.5 - np.exp(ratio**2 / 2.0 + log_ndtr(-ratio)))


def row_excess_means(rows: BoundRows, nu: tuple[float, float | np.ndarray]) -> np.ndarray:
    """Per-row excess mean for this round: by direction, and by kind for "at least".

    Args:
        rows: The battle's bound rows.
        nu: ``(up_to, at_least)`` excess means; ``at_least`` is one value per kind.

    Returns:
        ``(r,)``.
    """
    at_least = np.atleast_1d(np.asarray(nu[1], dtype=np.float64))
    per_row: np.ndarray = np.where(rows.direction < 0, float(nu[0]), at_least[rows.kind_rows])
    return per_row


def excess_inverse_means(rows: BoundRows, nu: tuple[float, float | np.ndarray]) -> np.ndarray:
    """Per-row ``1 / nu`` for this round (0 for a flat excess).

    Indexed by the row's kind (for "at least" rows), not only its direction.

    Args:
        rows: The battle's bound rows.
        nu: ``(up_to, at_least)`` excess means; ``at_least`` is one value per kind.

    Returns:
        ``(r,)``.
    """
    means = row_excess_means(rows, nu)
    finite = np.isfinite(means)
    inverse: np.ndarray = np.where(finite, 1.0 / np.where(finite, means, 1.0), 0.0)
    return inverse


def _gibbs_orthant(
    mean: np.ndarray, cov: np.ndarray, rng: np.random.Generator, sweeps: int
) -> np.ndarray:
    """Truncated-MVN draws by coordinate Gibbs, vectorised over candidates.

    Args:
        mean: ``(m, k)``.
        cov: ``(m, k, k)``.
        rng: Random generator.
        sweeps: Full passes over the coordinates.

    Returns:
        ``(m, k)``, all positive.
    """
    m, k = mean.shape
    precision = np.linalg.inv(cov)
    x = np.maximum(mean, _GIBBS_START_FLOOR * np.sqrt(np.diagonal(cov, axis1=1, axis2=2)))
    for _ in range(sweeps):
        for i in range(k):
            q_ii = precision[:, i, i]
            others = np.arange(k) != i
            shift = np.einsum("mj,mj->m", precision[:, i, others], (x - mean)[:, others]) / q_ii
            sd = 1.0 / np.sqrt(q_ii)
            centre = mean[:, i] - shift
            a = -centre / sd
            x[:, i] = truncnorm.rvs(a, np.inf, loc=centre, scale=sd, random_state=rng)
    return np.asarray(x)


def _exponential_rejection(
    precision: np.ndarray, tilt: np.ndarray, rng: np.random.Generator
) -> tuple[np.ndarray, np.ndarray]:
    """Exact draws from ``exp(-tilt'e - e'Qe/2)`` on ``e > 0`` where ``tilt > 0``.

    Proposes independent exponentials with rates ``tilt`` and accepts with
    ``exp(-e'Qe/2)``, which is at most 1 for a positive semi-definite ``Q``.

    Args:
        precision: ``(m, k, k)`` the matrix ``Q``.
        tilt: ``(m, k)`` the linear coefficient ``b``, all positive.
        rng: Random generator.

    Returns:
        ``(e, done)``: ``(m, k)`` draws and the ``(m,)`` mask of candidates that
        were accepted within the attempt budget.
    """
    m, k = tilt.shape
    out = np.zeros((m, k))
    pending = np.arange(m)
    for _ in range(_EXPONENTIAL_ROUNDS):
        x = rng.exponential(size=(len(pending), k)) / tilt[pending]
        quad = np.einsum("mi,mij,mj->m", x, precision[pending], x)
        ok = rng.uniform(size=len(pending)) < np.exp(-0.5 * quad)
        out[pending[ok]] = x[ok]
        pending = pending[~ok]
        if not pending.size:
            break
    done = np.ones(m, dtype=bool)
    done[pending] = False
    return out, done


def truncated_orthant_mvn(
    mean: np.ndarray, cov: np.ndarray, rng: np.random.Generator
) -> tuple[np.ndarray, SamplerCounts]:
    """Draw ``e ~ N(mean, cov)`` restricted to ``e > 0``, per candidate.

    ``k = 1`` is an exact truncated normal. ``k >= 2`` tries, in turn, exact
    exponential-envelope rejection (all tilts positive), exact rejection from the
    untruncated normal, then Gibbs sweeps; candidates per sampler are counted.

    Args:
        mean: ``(m, k)``.
        cov: ``(m, k, k)`` positive definite.
        rng: Random generator.

    Returns:
        ``(e, counts)`` with ``e`` of shape ``(m, k)``.
    """
    m, k = mean.shape
    if k == 1:
        sd = np.sqrt(cov[:, 0, 0])
        e = truncnorm.rvs(
            -mean[:, 0] / sd, np.inf, loc=mean[:, 0], scale=sd, size=m, random_state=rng
        )
        return np.asarray(e).reshape(m, 1), SamplerCounts(truncnorm=m)
    out = np.zeros((m, k))
    precision = np.linalg.inv(cov)
    tilt = -np.einsum("mij,mj->mi", precision, mean)
    pending = np.arange(m)
    n_exponential = 0
    tilted = np.all(tilt > 0.0, axis=1)
    if tilted.any():
        rows = np.flatnonzero(tilted)
        drawn, done = _exponential_rejection(precision[rows], tilt[rows], rng)
        out[rows[done]] = drawn[done]
        pending = np.setdiff1d(pending, rows[done])
        n_exponential = int(done.sum())
    n_start = int(pending.size)
    if pending.size:
        chol = np.linalg.cholesky(cov)
        for _ in range(_REJECTION_ROUNDS):
            z = rng.standard_normal((len(pending), k))
            x = mean[pending] + np.einsum("mij,mj->mi", chol[pending], z)
            ok = np.all(x > 0.0, axis=1)
            out[pending[ok]] = x[ok]
            pending = pending[~ok]
            if not pending.size:
                break
    if pending.size:
        out[pending] = _gibbs_orthant(mean[pending], cov[pending], rng, _GIBBS_SWEEPS)
    counts = SamplerCounts(
        exponential=n_exponential,
        untruncated=n_start - int(pending.size),
        gibbs=int(pending.size),
    )
    return out, counts


def condition_on_bounds(
    mean: np.ndarray,
    precision: np.ndarray,
    rows: BoundRows,
    z: np.ndarray,
    inv_nu: np.ndarray,
    rng: np.random.Generator,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, SamplerCounts]:
    """Condition each candidate's battle Gaussian on its bound rows.

    Args:
        mean: ``(m, n)`` posterior mean given the prior and the point rows.
        precision: ``(m, n, n)`` the matching precision.
        rows: The battle's bound rows, with ``local`` set.
        z: ``(r,)`` or ``(m, r)``: ``log X - c`` including any reconcile shift.
        inv_nu: ``(r,)`` or ``(m, r)``: ``1 / nu`` per row (0 for a flat excess).
        rng: Random generator.

    Returns:
        ``(mean, precision, e, counts)``: the conditional Gaussian given the
        drawn excess ``e`` (``(m, r)``), ready for a draw.
    """
    assert rows.local is not None
    local = rows.local
    d = rows.direction.astype(float)
    cov_y = np.linalg.inv(precision)
    cov_h = cov_y[:, local[:, None], local[None, :]] + np.diag(rows.sd**2)
    excess_cov = d[:, None] * cov_h * d[None, :]
    z = np.broadcast_to(z, (len(mean), len(local)))
    inv_nu = np.broadcast_to(inv_nu, (len(mean), len(local)))
    excess_mean = d * (mean[:, local] - z) - np.einsum("mij,mj->mi", excess_cov, inv_nu)
    e, counts = truncated_orthant_mvn(excess_mean, excess_cov, rng)

    pseudo = z + d * e
    weight = 1.0 / rows.sd**2
    post_precision = precision.copy()
    rhs = np.einsum("mij,mj->mi", precision, mean)
    for j, side in enumerate(local):
        post_precision[:, side, side] += weight[j]
        rhs[:, side] += weight[j] * pseudo[:, j]
    post_mean = np.linalg.solve(post_precision, rhs[..., None])[..., 0]
    return post_mean, post_precision, e, counts
