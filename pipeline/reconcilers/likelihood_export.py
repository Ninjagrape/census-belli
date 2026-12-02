"""What each side's own reports say, exported for the impute stage.

The impute stage used to recover this by dividing reconcile's side prior
``N(m0, s0^2)`` out of the neutral posterior. The prior is a Student-t, so for a
side far from ``m0`` (the largest and smallest armies) the posterior is wide and
near-bimodal and the Gaussian division judged it weak: 75 of 341 sides were
discarded, and impute's kept-pair log-ratio slope was 0.43
(``docs/handover-log/31-troop-numbers-diagnosis-2026-10-22.md``, Q2).

Here the likelihood is built directly from the side's **point rows** at the
fitted noise, with nothing to divide out:

* each point row contributes an adjusted log report ``y_r - o_r``, where ``o_r``
  is the row's regime, scope, source and era offset at its posterior mean;
* a row's Fisher information for a location parameter under Student-t(nu) noise
  of scale ``sigma_r`` is ``(nu + 1) / ((nu + 3) sigma_r^2)`` (``1 / sigma_r^2``
  for a Normal fit);
* rows combine by precision, so a side's likelihood is
  ``N(sum_r I_r (y_r - o_r) / sum_r I_r, 1 / sum_r I_r)``.

A side with no point row (bound-only) has no likelihood and is missing. Its bound
rows ("at least X" / "up to X") are exported separately (:class:`BoundExport`), with
reconcile's offset and noise for each, so impute can condition the side's imputed
total on them instead of ignoring them.

## Shared error

The offsets are uncertain, and shared across sides. Their effect on a side's
likelihood mean is exported as loadings on the shared parameters
``(g_unlabelled, a_era, offset_bar)``: the least-squares slope of the side's
per-draw likelihood mean on the centred draw of each. Impute draws one of the
exported parameter draws per round and shifts every side by its loading times
it, so the cross-battle correlation of the reconcile error survives. Offsets not
among the three (other regimes, source and scope terms beyond what ``offset_bar``
averages) stay as unmodelled shared error.
"""

from __future__ import annotations

from collections.abc import Callable
from dataclasses import dataclass
from typing import Final

import numpy as np

from pipeline.reconcilers.design import Design
from pipeline.reconcilers.summarise import _row_eta_and_var

_Draw = Callable[[str], np.ndarray]

__all__ = [
    "BOUND_EXPORT_VERSION",
    "POOLED_KIND",
    "LOADING_NAMES",
    "BoundExport",
    "LikelihoodExport",
    "combine_rows",
    "fisher_information",
    "likelihood_export",
    "regress_loadings",
]

LOADING_NAMES: Final[tuple[str, ...]] = ("g_unlabelled", "a_era", "offset_bar")
# A shared parameter this flat across draws carries no error to propagate.
_THETA_VARIANCE_FLOOR: Final[float] = 1e-12
# Version of the ``bnd_*`` npz block; impute refuses a version it does not know.
# 2: ``bnd_nu_lower_draws`` is ``(n_draws, n_kinds)`` and rows carry ``bnd_kind``
# (index into ``bnd_kind_names``). 1: one ``(n_draws,)`` lower excess, no kinds.
BOUND_EXPORT_VERSION: Final[int] = 2
# Column label of the single lower excess when reconcile did not split it by kind.
POOLED_KIND: Final[str] = "pooled"


@dataclass(frozen=True)
class BoundExport:
    """Bound rows of the neutral fit, one entry per row, for the impute stage.

    The direction is mapped here once, from the design's partitions (which are
    named for what ``pm.Censored`` does with them, see
    :mod:`pipeline.reconcilers.design`): ``censor_lower_at`` holds the "up to X"
    rows and gets ``direction = -1``; ``censor_upper_at`` holds "at least X" and
    gets ``+1``. Nothing downstream re-derives it.

    Attributes:
        side_pos: Position of the row's side in ``design.side_ids``.
        log_x: The stated figure, log scale.
        direction: ``+1`` "at least", ``-1`` "up to".
        c_mean: The row's offset ``eta - mu_side`` at the posterior mean.
        c_loadings: ``(r, p)`` slope of the offset on the centred shared
            parameters, columns in the order of the point loadings' names.
        sd: The row's noise sd (``likelihood_family: normal``, so reconcile's
            bound sd equals the row sd).
        nu_upper_draws: ``(n_draws,)`` mean excess of "up to" rows per thinned
            draw, row-aligned with ``draws``; NaN when the fit has none.
        nu_lower_draws: ``(n_draws, n_kinds)`` mean excess of "at least" rows, one
            column per entry of ``kind_names``, row-aligned with ``draws`` so one
            draw index gives a joint draw across kinds; NaN when the fit has none.
        kind: ``(r,)`` column of ``nu_lower_draws`` each "at least" row uses. "Up
            to" rows carry 0 and are not read through it (``nu_upper_draws`` is
            one parameter).
        kind_names: Labels of the ``nu_lower_draws`` columns: the bound kinds that
            have an "at least" row, or ``("pooled",)`` when reconcile fitted one
            shared lower excess.
    """

    side_pos: np.ndarray
    log_x: np.ndarray
    direction: np.ndarray
    c_mean: np.ndarray
    c_loadings: np.ndarray
    sd: np.ndarray
    nu_upper_draws: np.ndarray
    nu_lower_draws: np.ndarray
    kind: np.ndarray
    kind_names: tuple[str, ...]


@dataclass(frozen=True)
class LikelihoodExport:
    """Per-side likelihood summaries from the neutral fit, in ``design.side_ids`` order.

    Attributes:
        has_point: Whether the side has at least one point row.
        mean: Likelihood mean on the log scale, NaN where ``has_point`` is False.
        sd: Likelihood sd (Fisher), NaN where ``has_point`` is False.
        n_point_rows: Number of point rows behind each side's likelihood.
        loadings: ``(n_sides, p)`` shift of ``mean`` per unit of each shared
            parameter; zero rows for a side without a likelihood.
        loading_names: The ``p`` shared parameters kept, in column order.
        bounds: The bound rows, or None when the design has none.
    """

    has_point: np.ndarray
    mean: np.ndarray
    sd: np.ndarray
    n_point_rows: np.ndarray
    loadings: np.ndarray
    loading_names: tuple[str, ...]
    bounds: BoundExport | None = None


def fisher_information(sd: np.ndarray, nu: float | None) -> np.ndarray:
    """Fisher information about a location parameter, per observation.

    Args:
        sd: Scale of each observation (the model's ``sd``, not the Student-t's
            standard deviation).
        nu: Degrees of freedom, or None for Normal noise.

    Returns:
        ``(nu + 1) / ((nu + 3) sd^2)``; ``1 / sd^2`` when ``nu`` is None.
    """
    precision: np.ndarray = 1.0 / np.maximum(np.asarray(sd, dtype=float), 1e-12) ** 2
    if nu is None:
        return precision
    information: np.ndarray = precision * (nu + 1.0) / (nu + 3.0)
    return information


def combine_rows(
    adjusted: np.ndarray, information: np.ndarray, side_of_row: np.ndarray, n_sides: int
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Combine rows into per-side likelihoods by precision.

    Args:
        adjusted: Adjusted log reports, ``(n_rows,)`` or ``(n_draws, n_rows)``.
        information: Fisher information per row, ``(n_rows,)``.
        side_of_row: Position of each row's side, ``(n_rows,)``.
        n_sides: Number of sides.

    Returns:
        ``(mean, precision, n_rows)``. ``mean`` has the leading shape of
        ``adjusted`` with ``n_sides`` columns, NaN for a side with no row;
        ``precision`` and ``n_rows`` are ``(n_sides,)``.
    """
    precision = np.bincount(side_of_row, weights=information, minlength=n_sides)
    n_rows = np.bincount(side_of_row, minlength=n_sides)
    weighted = np.atleast_2d(adjusted) * information[None, :]
    totals = np.zeros((weighted.shape[0], n_sides))
    np.add.at(totals.T, side_of_row, weighted.T)
    with np.errstate(invalid="ignore", divide="ignore"):
        mean = np.where(precision > 0, totals / np.where(precision > 0, precision, 1.0), np.nan)
    if np.ndim(adjusted) == 1:
        mean = mean[0]
    return mean, precision, n_rows


def regress_loadings(
    mean_draws: np.ndarray, theta: np.ndarray, names: tuple[str, ...]
) -> tuple[np.ndarray, tuple[str, ...]]:
    """Slope of each side's per-draw likelihood mean on the centred shared parameters.

    Args:
        mean_draws: ``(n_draws, n_sides)``, NaN for a side without a likelihood.
        theta: ``(n_draws, len(names))`` draws of the shared parameters, row-aligned
            with ``mean_draws``.
        names: Column names of ``theta``.

    Returns:
        ``(loadings, kept_names)``: ``loadings`` is ``(n_sides, p)`` with ``p``
        the number of columns whose variance exceeds a floor, zero rows for a
        side without a likelihood.
    """
    n_draws, n_sides = mean_draws.shape
    keep = [i for i in range(theta.shape[1]) if float(np.var(theta[:, i])) > _THETA_VARIANCE_FLOOR]
    kept_names = tuple(names[i] for i in keep)
    if not keep or n_draws <= len(keep) + 1:
        return np.zeros((n_sides, 0)), ()
    centred = theta[:, keep] - theta[:, keep].mean(axis=0)
    has_mean = np.all(np.isfinite(mean_draws), axis=0)
    loadings = np.zeros((n_sides, len(keep)))
    if has_mean.any():
        target = mean_draws[:, has_mean]
        target = target - target.mean(axis=0)
        coef = np.linalg.lstsq(centred, target, rcond=None)[0]
        loadings[has_mean] = coef.T
    return loadings, kept_names


def bound_export(
    draw_mean: _Draw,
    draw_thinned: _Draw,
    design: Design,
    theta: np.ndarray,
    theta_names: tuple[str, ...],
    kept_names: tuple[str, ...],
) -> BoundExport | None:
    """Export the design's bound rows with reconcile's offset and noise for each.

    Args:
        draw_mean: As in :func:`likelihood_export`.
        draw_thinned: As in :func:`likelihood_export`; ``lambda_upper`` and
            ``lambda_lower`` are read from it when present.
        design: The design the fit used.
        theta: Thinned draws of the shared parameters, row-aligned with ``draw_thinned``.
        theta_names: Column names of ``theta``.
        kept_names: The loading columns the point export kept; the bound loadings
            are laid out on the same columns.

    Returns:
        The export, or None when the design has no bound row.
    """
    # design.py names the partitions for what pm.Censored does with them (lines
    # 16-17, 180-184): censor_lower_at holds "up to X" rows, censor_upper_at
    # "at least X" rows. The DB flags are not inverted; this is the one place the
    # direction is mapped.
    up_to, at_least = design.censor_lower_at, design.censor_upper_at
    rows = np.concatenate([up_to, at_least]).astype(int)
    if rows.size == 0:
        return None
    direction = np.concatenate([np.full(up_to.size, -1), np.full(at_least.size, 1)]).astype(np.int8)
    side_pos = design.side_index[rows]

    eta_mean, var_mean = _row_eta_and_var(draw_mean, design, rows)
    c_mean = eta_mean[0] - draw_mean("mu_side")[0, side_pos]
    eta_draws, _ = _row_eta_and_var(draw_thinned, design, rows)
    c_draws = eta_draws - draw_thinned("mu_side")[:, side_pos]
    loadings, names = regress_loadings(c_draws, theta, theta_names)
    aligned = np.zeros((rows.size, len(kept_names)))
    for column, name in enumerate(kept_names):
        if name in names:
            aligned[:, column] = loadings[:, names.index(name)]

    n_draws = theta.shape[0]

    def excess_draws(name: str) -> np.ndarray | None:
        try:
            draws = np.asarray(draw_thinned(name), dtype=np.float64)
        except KeyError:
            return None
        # Axis 0 must be the thinned draw axis the shared parameters use: a
        # (draw, kind) array reshaped to one axis would silently pair the wrong
        # excess with each draw of theta.
        if draws.ndim == 0 or draws.shape[0] != n_draws:
            raise ValueError(
                f"{name} draws have shape {draws.shape}; axis 0 must be the {n_draws} thinned draws"
            )
        return draws

    upper = excess_draws("lambda_upper")
    if upper is None:
        nu_upper = np.full(n_draws, np.nan)
    elif upper.ndim != 1:
        raise ValueError(f"lambda_upper draws have shape {upper.shape}; expected ({n_draws},)")
    else:
        nu_upper = upper

    lower = excess_draws("lambda_lower")
    kind = np.zeros(rows.size, dtype=np.int64)
    if lower is None:
        nu_lower = np.full((n_draws, 1), np.nan)
        kind_names: tuple[str, ...] = (POOLED_KIND,)
    elif lower.ndim == 1:
        nu_lower = lower[:, None]
        kind_names = (POOLED_KIND,)
    elif lower.ndim == 2:
        kind_names = design.lower_bound_kinds
        if lower.shape[1] != len(kind_names):
            raise ValueError(
                f"lambda_lower draws have {lower.shape[1]} columns but the design has "
                f"{len(kind_names)} lower-bound kinds {kind_names}"
            )
        nu_lower = lower
        is_lower = direction > 0
        kind[is_lower] = design.bound_kind_index(rows[is_lower], kind_names)
    else:
        raise ValueError(f"lambda_lower draws have shape {lower.shape}; expected 1 or 2 axes")

    return BoundExport(
        side_pos=side_pos.astype(np.int64),
        log_x=design.log_y[rows].astype(np.float64),
        direction=direction,
        c_mean=c_mean.astype(np.float64),
        c_loadings=aligned,
        sd=np.sqrt(var_mean[0]).astype(np.float64),
        nu_upper_draws=nu_upper,
        nu_lower_draws=nu_lower,
        kind=kind,
        kind_names=kind_names,
    )


def likelihood_export(
    draw_mean: _Draw,
    draw_thinned: _Draw,
    design: Design,
    theta: np.ndarray,
    theta_names: tuple[str, ...] = LOADING_NAMES,
    *,
    has_nu: bool,
    has_contamination: bool = False,
) -> LikelihoodExport:
    """Build every side's likelihood from a fitted neutral model.

    Args:
        draw_mean: Name to the posterior mean of that variable, with a leading
            axis of length 1 (the shape :func:`pipeline.reconcilers.summarise._row_eta_and_var`
            reads).
        draw_thinned: Name to the thinned posterior draws, leading axis the draws.
        design: The design the fit used.
        theta: Thinned draws of the shared parameters, row-aligned with
            ``draw_thinned``.
        theta_names: Column names of ``theta``.
        has_nu: Whether the fit is Student-t (``nu`` is a variable).
        has_contamination: Whether the fit is the contaminated mixture.

    Returns:
        The export.

    Raises:
        ValueError: If the design has bound rows and the fit is not
            ``likelihood_family: normal``. The exported bound sd equals the row
            sd only for a Normal family; the Student-t and mixture families
            inflate it in the model, and exporting the unscaled value would
            silently disagree with what reconcile fitted.
    """
    n_sides = design.n_sides
    has_bounds = bool(design.censor_lower_at.size or design.censor_upper_at.size)
    if has_bounds and (has_nu or has_contamination):
        raise ValueError(
            "bound rows are exported for impute only under likelihood_family: normal "
            "(the other families scale the bound sd inside the model)"
        )
    rows = design.point_rows
    mean = np.full(n_sides, np.nan)
    sd = np.full(n_sides, np.nan)
    n_rows = np.zeros(n_sides, dtype=np.int64)
    has_point = np.zeros(n_sides, dtype=bool)
    if rows.size == 0:
        return LikelihoodExport(
            has_point,
            mean,
            sd,
            n_rows,
            np.zeros((n_sides, 0)),
            (),
            bound_export(draw_mean, draw_thinned, design, theta, theta_names, ()),
        )

    side_of_row = design.side_index[rows]
    y = design.log_y[rows]
    nu = float(draw_mean("nu").reshape(-1)[0]) if has_nu else None

    def offsets(draw: _Draw) -> np.ndarray:
        eta, _ = _row_eta_and_var(draw, design, rows)
        shared = draw("mu_side")[:, design.side_index[rows]]
        result: np.ndarray = eta - shared
        return result

    eta_mean, var_mean = _row_eta_and_var(draw_mean, design, rows)
    info = fisher_information(np.sqrt(var_mean[0]), nu)
    base_offset = eta_mean[0] - draw_mean("mu_side")[0, side_of_row]
    mean_side, precision, n_rows = combine_rows(y - base_offset, info, side_of_row, n_sides)
    has_point = precision > 0
    mean = np.where(has_point, mean_side, np.nan)
    sd = np.where(has_point, 1.0 / np.sqrt(np.where(has_point, precision, 1.0)), np.nan)

    adjusted_draws = y[None, :] - offsets(draw_thinned)
    mean_draws, _, _ = combine_rows(adjusted_draws, info, side_of_row, n_sides)
    loadings, kept = regress_loadings(mean_draws, theta, theta_names)
    bounds = bound_export(draw_mean, draw_thinned, design, theta, theta_names, kept)
    return LikelihoodExport(has_point, mean, sd, n_rows, loadings, kept, bounds)
