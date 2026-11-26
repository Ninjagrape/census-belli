"""
The reconcile stage: conflicting troop and casualty reports to single estimates.

Everything upstream of this module -- the loader, the design matrix, the
hierarchical model, the posterior summary -- has existed since 2026-09-24
(docs/handover-log.md §19) and has been exercised only against synthetic data or a
fixture database. This module is what finally calls all of it in sequence
against a real connection and commits the first estimate this project has
ever published. There is no fallback path that skips the database: reconcile
produces nothing except database writes, so a stage with no connection has
nothing to do and fails loudly rather than reporting a hollow success.

## The write sequence

Troops and casualties are fit as two independent models against two
different report subsets (see ``pipeline/reconcilers/design.py``), but they
share **one** ``model_runs`` row per stage invocation rather than one each.
That is not the more obvious design -- each quantity has its own posterior --
and it is deliberate, not an economy:

``agents/reconcile.yaml``'s ``model_convergence`` gate reads the *newest*
completed run of ``model_type='source_disagreement'`` (there is one model
type, not one per quantity), and ``estimates_are_not_stale`` compares every
side's ``est_troops_run_id`` against ``MAX(run_id)`` for that same model
type. Two rows per invocation would mean whichever quantity is fit second
is the only one either gate can ever see: the other quantity's convergence
goes ungated, and its estimates read permanently stale against a `MAX(run_id)`
that belongs to a different quantity's fit entirely. One row per invocation,
carrying both quantities' diagnostics, is what makes both gates measure what
they claim to.

For a stage invocation with at least one usable report of either quantity:

1. Insert one ``model_runs`` row (``started_at`` set, ``completed_at`` NULL).
   The run id is needed *before* sampling: it is what
   :func:`~pipeline.reconcilers.summarise.summarise_fit` stamps every
   estimate and bias with, for both quantities alike.
2. For each quantity that has at least one usable report: build and sample
   its model, summarise the posterior into
   :class:`~pipeline.reconcilers.records.SideEstimate` and
   :class:`~pipeline.reconcilers.records.SourceBias` records, and UPDATE
   every estimated side and every fitted source -- all under the one run id
   from step 1.
   Troops is fitted twice: the published fit, then a regime-neutral fit on
   the same design (``build_model(neutral=True)``) whose estimates serve force
   ratios. Both belong to the one run id, and the neutral diagnostics sit in
   their own ``troops_neutral`` block, outside the rolled-up ``"worst"``, so
   ``model_convergence`` keeps meaning the published fits and the separate
   ``neutral_fit_converged`` gate speaks for the neutral one. Neutral
   estimates and ``neutral_draws_run{run_id}.npz`` are written only when it
   passes the same write thresholds; there is no fallback to published ones.
3. Stamp the ``model_runs`` row complete, with a diagnostics payload holding
   each fitted quantity's own diagnostics plus a rolled-up ``"worst"``
   object (the max rhat, min ESS and summed divergences across whichever
   quantities were fit) -- see :func:`_combined_worst`. That ``"worst"``
   object is what ``pipeline.quality``'s ``diagnostics_json`` handler reads.

If step 2 raises for either quantity, the row from step 1 is left with
``completed_at`` NULL -- which is what makes ``model_run_recorded`` correctly
fail rather than pass on a run that never finished -- and the exception
propagates; whatever the *other* quantity already wrote to ``battle_sides``
or ``sources`` stays written, but the run itself is never marked complete, so
nothing downstream can point at it as a finished fit. A stage invocation
with no usable reports of either quantity gets no ``model_runs`` row at all:
an empty fit would sample nothing but its own priors and report clean
convergence on no evidence.

## Owning the connection

``pipeline/orchestrator.py``'s ``run_stage`` calls ``runner_module.run(spec)``
with no ``context`` at all, so ``context is None`` is not a hypothetical path
-- it is what a real pipeline run does. When the stage is not handed an open
connection it opens its own via :func:`pipeline.db.get_connection`, which
commits on a clean exit and rolls back on an exception (see ``crawl.py`` and
``resolve.py`` for the same pattern).

That matters for step 1 above. On a connection this stage owns, the started
row is committed immediately after the insert, *before* either quantity is
sampled, so a later exception's rollback (scoped to whatever has happened
since that commit) cannot also erase the row that a reader needs to see the
run attempted and failed. On a connection the caller supplied (a test's
transaction fixture, or a future orchestrator that manages its own commit
boundary), this stage never calls ``commit()`` or ``rollback()`` at all --
the caller owns that decision, exactly as ``resolve.py`` and ``crawl.py``
already do for a connection they did not open.
"""

from __future__ import annotations

import math
from dataclasses import asdict, dataclass
from datetime import UTC, datetime
from pathlib import Path
from typing import Any, Final, cast

import structlog

from pipeline.db import get_connection
from pipeline.parallel import map_ordered, resolve_workers
from pipeline.paths import data_path
from pipeline.reconcilers import store
from pipeline.reconcilers.design import (
    DEFAULT_MIN_BATTLES_PER_SOURCE_EFFECT,
    Design,
    build_design,
)
from pipeline.reconcilers.load import (
    DEFAULT_LONE_BRANCH_OFFSET_BRANCHES,
    DEFAULT_MIN_PLAUSIBLE_TROOPS,
    SPAN_ERROR_LOG_RATIO,
    SPAN_WARN_LOG_RATIO,
    classify_sides,
    load_reports,
    validate_lone_branch_offset_branches,
    write_unfillable,
)
from pipeline.reconcilers.model import (
    _UNLABELLED_WEIGHT,
    DEFAULT_PRIORS_PATH,
    InflationPrior,
    ModelPriors,
    SamplerSettings,
    build_model,
    load_inflation_prior,
    noise_prior_medians,
    sample,
)
from pipeline.reconcilers.neutral import NeutralSummary, summarise_neutral, write_neutral_draws
from pipeline.reconcilers.prior_check import (
    DEFAULT_DRAWS,
    DEFAULT_SEED,
    DEFAULT_TROOP_BOUNDS,
    prior_predictive_check,
)
from pipeline.reconcilers.records import Quantity, ReconcileCounts, Report
from pipeline.reconcilers.recovery import RecoverySettings
from pipeline.reconcilers.report import build_report, write_report
from pipeline.reconcilers.summarise import (
    DEFAULT_MAX_MEDIAN_MCSE_LOG,
    DEFAULT_MAX_QUANTILE_MCSE_FRAC,
    SummaryResult,
    summarise_fit,
)
from pipeline.stages.base import StageContext

__all__ = ["run"]

logger = structlog.get_logger()

# Read by the orchestrator: this stage commits its own run row before sampling
# so a failed fit stays inspectable, which needs a connection it controls.
OWNS_DB_CONNECTION = True


def default_processed_root() -> Path:
    """Return the processed-data directory under the current data root."""
    return data_path("processed")


# Fit order only; both quantities share one model_runs row (see the module
# docstring), so there is no "which one is latest" question any more.
_QUANTITIES: Final[tuple[str, ...]] = ("troops", "casualties")


def _combined_worst(per_quantity: dict[str, dict[str, Any]]) -> dict[str, Any]:
    """Roll up the worst rhat, worst ESS and total divergences across quantities.

    Each quantity's own diagnostics dict (from
    :func:`~pipeline.reconcilers.summarise.summarise_fit`) already carries a
    ``"worst"`` object of this shape for its own posterior; this combines
    those across however many quantities were actually fit this run, which is
    the object ``pipeline.quality``'s ``diagnostics_json`` handler reads back
    for ``model_convergence``.

    Args:
        per_quantity: Each fitted quantity's diagnostics payload, keyed by
            quantity. Only quantities that were actually fit appear here.

    Returns:
        ``{"max_rhat": ..., "min_ess_bulk": ..., "divergences": ...,
        "n_sides_mcse_fail": ..., "worst_side": ...}``, with
        ``None`` for a metric no quantity's payload carried a finite value
        for at all (e.g. a single-chain fit, where rhat is undefined).
    """
    max_rhats: list[float] = []
    min_esses: list[float] = []
    divergence_counts: list[int] = []
    mcse_fail_counts: list[int] = []
    worst_sides: list[dict[str, Any]] = []
    for diagnostics in per_quantity.values():
        worst = diagnostics.get("worst") or {}
        if worst.get("max_rhat") is not None:
            max_rhats.append(float(worst["max_rhat"]))
        if worst.get("min_ess_bulk") is not None:
            min_esses.append(float(worst["min_ess_bulk"]))
        if worst.get("divergences") is not None:
            divergence_counts.append(int(worst["divergences"]))
        if worst.get("n_sides_mcse_fail") is not None:
            mcse_fail_counts.append(int(worst["n_sides_mcse_fail"]))
        if worst.get("worst_side") is not None:
            worst_sides.append({**worst["worst_side"], "quantity": diagnostics.get("quantity")})

    return {
        "max_rhat": max(max_rhats) if max_rhats else None,
        "min_ess_bulk": min(min_esses) if min_esses else None,
        "divergences": sum(divergence_counts) if divergence_counts else None,
        "n_sides_mcse_fail": sum(mcse_fail_counts) if mcse_fail_counts else None,
        "worst_side": max(worst_sides, key=lambda w: w.get("mcse_frac") or 0.0)
        if worst_sides
        else None,
    }


def _write_thresholds(params: dict[str, Any]) -> dict[str, float]:
    """Read the limits a fit must clear before its estimates are written.

    Args:
        params: The spec's ``params`` mapping.

    Returns:
        ``max_rhat``, ``min_ess_bulk``, ``max_divergences`` and
        ``max_quantile_mcse_frac``, ``max_median_mcse_log`` and
        ``min_chain_zd_sd``. Recorded in the run's config so
        ``neutral_fit_converged`` judges by what the run used.
    """
    return {
        "max_rhat": float(params.get("write_max_rhat", 1.05)),
        "min_ess_bulk": float(params.get("write_min_ess_bulk", 400)),
        "max_divergences": float(params.get("write_max_divergences", 0)),
        "max_quantile_mcse_frac": _max_quantile_mcse_frac(params),
        "max_median_mcse_log": _max_median_mcse_log(params),
        "min_chain_zd_sd": float(params.get("write_min_chain_zd_sd", 0.5)),
    }


def _noise_cutoff_year(params: dict[str, Any]) -> int | None:
    """Read the year before which a row takes the wider ancient noise prior.

    Args:
        params: The spec's ``params`` mapping.

    Returns:
        ``noise_ancient_cutoff_year``, or None to use ``ancient_cutoff_year``.
    """
    value = params.get("noise_ancient_cutoff_year")
    return None if value is None else int(value)


def _max_quantile_mcse_frac(params: dict[str, Any]) -> float:
    """Read the limit on a side's quantile MCSE as a share of its interval width."""
    return float(params.get("write_max_quantile_mcse_frac", DEFAULT_MAX_QUANTILE_MCSE_FRAC))


def _max_median_mcse_log(params: dict[str, Any]) -> float:
    """Read the absolute limit on a side's median MCSE, in log units."""
    return float(params.get("write_max_median_mcse_log", DEFAULT_MAX_MEDIAN_MCSE_LOG))


def _passes_global_thresholds(worst: dict[str, Any], params: dict[str, Any]) -> bool:
    """Whether a fit clears the global gate that decides whether any side is written.

    Args:
        worst: A diagnostics payload's ``"worst"`` object.
        params: The spec's ``params`` mapping, for the ``write_*`` thresholds.

    Returns:
        True when rhat (every variable, side variables included), bulk ESS of
        the global variables and divergences are all acceptable. Per-side MCSE
        failures are not part of it: those sides are written with a widened interval.
    """
    return not _global_failures(worst, params)


def _mcse_failed_limits(worst: dict[str, Any]) -> dict[int, str]:
    """The sides whose quantile MCSE breaks a limit, with the limit each breaks.

    Args:
        worst: A diagnostics payload's ``"worst"`` object.

    Returns:
        Side id to ``"relative"`` or ``"absolute"``; empty when none failed or the
        payload predates the field.
    """
    limits = worst.get("mcse_failed_limits") or {}
    ids = worst.get("mcse_failed_side_ids") or []
    return {int(side_id): str(limits.get(str(side_id), "relative")) for side_id in ids}


def _failed_thresholds(worst: dict[str, Any], params: dict[str, Any]) -> list[str]:
    """Name each write threshold a fit's worst diagnostics breach.

    Args:
        worst: A diagnostics payload's ``"worst"`` object.
        params: The spec's ``params`` mapping, for the ``write_*`` thresholds.

    Returns:
        Short descriptions such as ``"max_rhat 1.2 > 1.05"``; empty when the fit
        clears every threshold.
    """
    failed = _global_failures(worst, params)
    failed.extend(_mcse_failures(worst, params))
    return failed


def _global_failures(worst: dict[str, Any], params: dict[str, Any]) -> list[str]:
    """Name each global write threshold (rhat, global ESS, divergences) a fit breaches."""
    limits = _write_thresholds(params)
    max_rhat, min_ess, max_div = (
        limits["max_rhat"],
        limits["min_ess_bulk"],
        int(limits["max_divergences"]),
    )
    rhat = worst.get("max_rhat") or 0.0
    ess = worst.get("min_ess_bulk") or 0.0
    divergences = worst.get("divergences") or 0
    failed: list[str] = []
    # NaN compares False against every threshold, so a diverged fit with a NaN
    # diagnostic would otherwise sail through the gate.
    if not math.isfinite(rhat) or rhat > max_rhat:
        failed.append(f"max_rhat {rhat:.3g} > {max_rhat:g}")
    if not math.isfinite(ess) or ess < min_ess:
        failed.append(f"min_ess_bulk {ess:.0f} < {min_ess:g}")
    if divergences > max_div:
        failed.append(f"divergences {divergences} > {max_div}")
    failed.extend(_frozen_chain_failures(worst, limits["min_chain_zd_sd"]))
    return failed


def _frozen_chain_failures(worst: dict[str, Any], min_zd_sd: float) -> list[str]:
    """Describe chains whose marginalised ``zd`` barely moves, judged at the write limit.

    Payloads from before the diagnostic existed carry no ``chain_zd_sd`` and pass.
    So do fits with no marginalised sides (casualty fits, non-Normal likelihoods),
    where ``chain_health`` reports ``chain_zd_sd`` as None: a frozen chain is not
    detected here in those fits, and only rhat and ESS apply.
    """
    sds = worst.get("chain_zd_sd")
    if not sds:
        return []
    frozen = [c for c, sd in enumerate(sds) if sd < min_zd_sd]
    if not frozen:
        return []
    low = min(sds[c] for c in frozen)
    return [f"frozen chains {frozen} (median marginal zd sd {low:.3g} < {min_zd_sd:g})"]


def _mcse_failures(worst: dict[str, Any], params: dict[str, Any]) -> list[str]:
    """Describe the per-side MCSE breach, if any, as one line."""
    limits = _write_thresholds(params)
    n_mcse_fail = int(worst.get("n_sides_mcse_fail") or 0)
    failed: list[str] = []
    if n_mcse_fail:
        side = worst.get("worst_side") or {}
        failed.append(
            f"{n_mcse_fail} sides with a quantile MCSE above "
            f"{limits['max_quantile_mcse_frac']:g} of their interval width or a median "
            f"MCSE above {limits['max_median_mcse_log']:g} in log units "
            f"(worst side {side.get('side')}, {side.get('limit')} limit, "
            f"mcse_frac {side.get('mcse_frac')}, mcse {side.get('mcse')})"
        )
    return failed


def _warn_low_precision(quantity: str, worst: dict[str, Any], run_id: int) -> None:
    """Warn about sides written with a widened interval for their quantile MCSE.

    Args:
        quantity: ``"troops"``, ``"troops_neutral"`` or ``"casualties"``.
        worst: A diagnostics payload's ``"worst"`` object.
        run_id: The run the sides were written under.
    """
    limits = _mcse_failed_limits(worst)
    if not limits:
        return
    logger.warning(
        "reconcile_low_precision_sides",
        quantity=quantity,
        run_id=run_id,
        side_ids=sorted(limits),
        limits={str(k): v for k, v in sorted(limits.items())},
        hint="written with the interval widened by twice each bound's quantile MCSE",
    )


def _prior_check(model: Any, design: Design, params: dict[str, Any]) -> dict[str, Any]:
    """Run the prior predictive check with the spec's parameters.

    Args:
        model: The built, unsampled model.
        design: The design it was built from.
        params: The spec's ``params`` mapping.

    Returns:
        The block from :func:`~pipeline.reconcilers.prior_check.prior_predictive_check`.
    """
    return prior_predictive_check(
        model,
        design,
        draws=int(params.get("prior_predictive_draws", DEFAULT_DRAWS)),
        seed=int(params.get("prior_predictive_seed", DEFAULT_SEED)),
        troop_bounds=(
            float(params.get("prior_predictive_min_troops", DEFAULT_TROOP_BOUNDS[0])),
            float(params.get("prior_predictive_max_troops", DEFAULT_TROOP_BOUNDS[1])),
        ),
    )


@dataclass(frozen=True)
class _FitTask:
    """Everything one worker needs to fit and summarise one model, as plain data.

    Workers rebuild the ``pm.Model`` from ``design`` (arrays); no connection,
    model object or closure crosses the process boundary.

    Attributes:
        kind: ``"published"`` (the quantity's fit) or ``"neutral"`` (the
            regime-neutral second troops fit).
        quantity: ``"troops"`` or ``"casualties"``.
        design: The quantity's design.
        priors: The quantity's hierarchy scales.
        inflation: The fitted claim-regime inflation prior.
        params: The spec's ``params`` mapping.
        reports: Every loaded report.
        ancient_cutoff_year: The era fallback's cutoff year.
        ci_mass: The credible interval's total mass.
        run_id: The shared ``model_runs`` id.
        computed_at: The timestamp to stamp estimates with.
    """

    kind: str
    quantity: str
    design: Design
    priors: ModelPriors
    inflation: InflationPrior
    params: dict[str, Any]
    reports: list[Report]
    ancient_cutoff_year: int
    ci_mass: float
    run_id: int
    computed_at: datetime


@dataclass(frozen=True)
class _FitDone:
    """A worker's result: the summary (small; the trace stays in the worker)."""

    summary: SummaryResult | NeutralSummary
    prior_predictive: dict[str, Any]


def _describe_task(task: _FitTask) -> str:
    return f"reconcile {task.quantity} {task.kind} fit"


def _run_fit_task(task: _FitTask) -> _FitDone:
    """Build, check, sample and summarise one model. Touches no database.

    Module-level so a spawned worker can import it. Seeds come from
    ``task.params`` exactly as in a sequential run.

    Raises:
        Exception: Whatever sampling raises, re-raised after logging.
    """
    params = task.params
    neutral = task.kind == "neutral"
    model = build_model(
        task.design,
        priors=task.priors,
        inflation=task.inflation,
        neutral=neutral,
        ancient_cutoff_year=task.ancient_cutoff_year,
    )
    # Before the fit, with its own seed: the prior sampler does not touch the
    # posterior's seed stream. The neutral fit has its own, tighter era prior and
    # no regime offsets, so the published fit's prior check says nothing about it.
    prior_predictive = _prior_check(model, task.design, params)
    try:
        idata = sample(model, SamplerSettings.from_params(params))
    except Exception:
        logger.error(
            "reconcile_neutral_sampling_failed" if neutral else "reconcile_sampling_failed",
            quantity=task.quantity,
            run_id=task.run_id,
            hint="model_runs row left incomplete; model_run_recorded will fail",
        )
        raise

    if neutral:
        troops = [r for r in task.reports if r.quantity == "troops"]
        return _FitDone(
            summarise_neutral(
                idata,
                task.design,
                {r.side_id: r.battle_id for r in troops},
                run_id=task.run_id,
                ci_mass=task.ci_mass,
                max_quantile_mcse_frac=_max_quantile_mcse_frac(params),
                max_median_mcse_log=_max_median_mcse_log(params),
                year_of_side={r.side_id: r.year_astronomical for r in troops},
                recovery=RecoverySettings.from_params(params),
                ancient_cutoff_year=task.ancient_cutoff_year,
                noise_medians=noise_prior_medians(task.priors, task.inflation),
                battle_nu=task.priors.side_prior_nu,
                inflation=task.inflation,
            ),
            prior_predictive,
        )
    return _FitDone(
        summarise_fit(
            idata,
            task.design,
            task.reports,
            run_id=task.run_id,
            ci_mass=task.ci_mass,
            inflation=task.inflation,
            priors=task.priors,
            computed_at=task.computed_at,
            max_quantile_mcse_frac=_max_quantile_mcse_frac(params),
            max_median_mcse_log=_max_median_mcse_log(params),
            recovery=RecoverySettings.from_params(params),
            ancient_cutoff_year=task.ancient_cutoff_year,
        ),
        prior_predictive,
    )


def _write_neutral(
    conn: Any,
    done: _FitDone,
    *,
    params: dict[str, Any],
    run_id: int,
    processed_root: Path,
) -> dict[str, Any]:
    """Write the regime-neutral troops fit if it converged (parent process only).

    Returns:
        The ``troops_neutral`` diagnostics block, including whether the fit was
        written.
    """
    summary = done.summary
    assert isinstance(summary, NeutralSummary)
    summary.diagnostics["prior_predictive_neutral"] = done.prior_predictive
    worst = summary.diagnostics["worst"]
    written = _passes_global_thresholds(worst, params)
    summary.diagnostics["written"] = written
    if not written:
        logger.error(
            "reconcile_neutral_fit_not_written",
            run_id=run_id,
            worst=worst,
            hint="no neutral estimates or draws file; see neutral_fit_converged",
        )
        return summary.diagnostics

    store.write_neutral_estimates(conn, summary.estimates)
    store.clear_unmodelled_neutral(conn, side_ids={e.side_id for e in summary.estimates})
    database, started_at = store.run_fingerprint(conn, run_id)
    write_neutral_draws(
        summary,
        processed_root=processed_root,
        run_id=run_id,
        database=database,
        started_at=started_at,
    )
    _warn_low_precision("troops_neutral", worst, run_id)
    return summary.diagnostics


def _write_quantity(
    conn: Any,
    done: _FitDone,
    task: _FitTask,
    *,
    counts: ReconcileCounts,
) -> dict[str, Any]:
    """Write one quantity's estimates if its fit converged (parent process only).

    Returns:
        This quantity's diagnostics payload from
        :func:`~pipeline.reconcilers.summarise.summarise_fit`.
    """
    summary = done.summary
    assert isinstance(summary, SummaryResult)
    quantity, params, run_id = task.quantity, task.params, task.run_id
    summary.diagnostics["prior_predictive"] = done.prior_predictive

    # Write only a converged fit. The model_convergence gate runs after the
    # stage, so writing first let an unconverged run overwrite the last good
    # estimates before anything could object. The run row and its diagnostics
    # are still recorded, so the gate fails loudly; the old estimates stand.
    worst = summary.diagnostics.get("worst", {})
    if _passes_global_thresholds(worst, params):
        # Sides that fail only their own quantile MCSE are written with the
        # interval widened in summarise_fit; they are listed, not withheld.
        counts.sides_estimated += store.write_side_estimates(conn, summary.side_estimates)
        counts.sources_updated += store.write_source_biases(conn, summary.source_biases)
        store.clear_unmodelled(
            conn,
            cast(Quantity, quantity),
            side_ids={e.side_id for e in summary.side_estimates},
            source_ids={r.source_id for r in task.reports if r.quantity == quantity},
        )
        _warn_low_precision(quantity, worst, run_id)
    else:
        logger.error(
            "reconcile_fit_not_written",
            quantity=quantity,
            run_id=run_id,
            worst=worst,
            hint="estimates left at their previous values; see model_convergence",
        )
        store.log_withheld_sides(
            conn,
            cast(Quantity, quantity),
            side_ids=set(task.design.side_ids),
            run_id=run_id,
            reason="; ".join(_failed_thresholds(worst, params)),
        )
    return summary.diagnostics


def _plan_fits(
    *,
    quantities: list[str],
    reports: list[Report],
    params: dict[str, Any],
    ancient_cutoff_year: int,
    ci_mass: float,
    inflation: InflationPrior,
    run_id: int,
    computed_at: datetime,
    counts: ReconcileCounts,
) -> list[_FitTask]:
    """Build every design (in the parent, where ``counts`` lives) and list the fits.

    Order is the sequential order: per quantity its published fit, then for
    troops the regime-neutral second fit on the same design.
    """
    tasks: list[_FitTask] = []
    for quantity in quantities:
        priors = ModelPriors.from_params(params, quantity=quantity)
        design = build_design(
            reports,
            quantity=quantity,
            ancient_cutoff_year=ancient_cutoff_year,
            counts=counts,
            min_battles_per_source_effect=int(
                params.get("min_battles_per_source_effect", DEFAULT_MIN_BATTLES_PER_SOURCE_EFFECT)
            ),
            merge_ranges=bool(params.get("merge_ranges", True)),
            noise_cutoff_year=_noise_cutoff_year(params),
        )
        for kind in ("published", "neutral") if quantity == "troops" else ("published",):
            tasks.append(
                _FitTask(
                    kind=kind,
                    quantity=quantity,
                    design=design,
                    priors=priors,
                    inflation=inflation,
                    params=params,
                    reports=reports,
                    ancient_cutoff_year=ancient_cutoff_year,
                    ci_mass=ci_mass,
                    run_id=run_id,
                    computed_at=computed_at,
                )
            )
    return tasks


def _span_guard_diagnostics(counts: ReconcileCounts) -> dict[str, Any]:
    """Build the span guard's block for the run's diagnostics.

    The ``troop_span_guard`` and ``troop_span_warnings`` checks read the counts;
    the side list is for whoever opens the failing check.

    Args:
        counts: The run's counters, after ``load_reports``.

    Returns:
        Warning and error counts and one entry per flagged side.
    """
    return {
        "n_warnings": counts.troop_span_warnings,
        "n_errors": counts.troop_span_errors,
        "sides": list(counts.span_findings),
    }


def _run_body(
    conn: Any,
    *,
    params: dict[str, Any],
    processed_root: Path,
    ancient_cutoff_year: int,
    ci_mass: float,
    model_type: str,
    inflation_path: Path,
    owns_connection: bool,
) -> None:
    """Run the whole stage against an open connection.

    Args:
        conn: An open database connection.
        params: The spec's ``params`` mapping.
        processed_root: Where to write ``reconciliation_report.json``.
        ancient_cutoff_year: The era fallback's cutoff year.
        ci_mass: The credible interval's total mass.
        model_type: ``model_runs.model_type`` for every run this stage
            writes.
        inflation_path: Where to read the fitted claim-regime inflation
            prior from.
        owns_connection: Whether this stage opened ``conn`` itself. See the
            module docstring.
    """
    computed_at = datetime.now(UTC)
    counts = ReconcileCounts()

    min_plausible_troops = float(params.get("min_plausible_troops", DEFAULT_MIN_PLAUSIBLE_TROOPS))
    exclude_campaigns = bool(params.get("exclude_campaigns", True))
    reports = load_reports(
        conn,
        ancient_cutoff_year=ancient_cutoff_year,
        counts=counts,
        min_plausible_troops=min_plausible_troops,
        span_warn_log=float(params.get("troop_span_warn_log", SPAN_WARN_LOG_RATIO)),
        span_error_log=float(params.get("troop_span_error_log", SPAN_ERROR_LOG_RATIO)),
        exclude_campaigns=exclude_campaigns,
        lone_branch_offset_branches=validate_lone_branch_offset_branches(
            params.get("lone_branch_offset_branches", DEFAULT_LONE_BRANCH_OFFSET_BRANCHES)
        ),
    )

    # Unfillable sides are a fact about the loaded reports, not about
    # whether a model ever gets fit from them, so this runs regardless of
    # what happens to either quantity's fit below.
    _modellable, unfillable = classify_sides(
        reports,
        conn,
        min_plausible_troops=min_plausible_troops,
        exclude_campaigns=exclude_campaigns,
    )
    write_unfillable(conn, unfillable, counts)
    if owns_connection:
        conn.commit()

    inflation = load_inflation_prior(inflation_path)

    quantities_with_reports = [q for q in _QUANTITIES if any(r.quantity == q for r in reports)]

    run_ids: dict[str, int | None] = {quantity: None for quantity in _QUANTITIES}
    diagnostics_by_quantity: dict[str, dict[str, Any] | None] = {
        quantity: None for quantity in _QUANTITIES
    }

    if not quantities_with_reports:
        logger.warning(
            "reconcile_no_usable_reports",
            hint="no usable troops or casualties reports at all; writing nothing",
        )
    else:
        sampler_settings = SamplerSettings.from_params(params)
        config_payload: dict[str, Any] = {
            "quantities": quantities_with_reports,
            "sampler": asdict(sampler_settings),
            "inflation": asdict(inflation),
            "ancient_cutoff_year": ancient_cutoff_year,
            "ci_mass": ci_mass,
            "write_thresholds": _write_thresholds(params),
            "priors": {
                quantity: asdict(ModelPriors.from_params(params, quantity=quantity))
                for quantity in quantities_with_reports
            },
        }
        run_name = (
            f"reconcile_{'_'.join(quantities_with_reports)}"
            f"_{sampler_settings.random_seed}_{computed_at:%Y%m%dT%H%M%SZ}"
        )
        run_id = store.start_model_run(
            conn, model_type=model_type, run_name=run_name, config=config_payload
        )
        if owns_connection:
            # Durable before either quantity is sampled. See the module
            # docstring: a sampling failure below re-raises, and this row
            # must survive that as an inspectable incomplete run rather than
            # vanish with whatever get_connection() rolls back on the way
            # out.
            conn.commit()

        per_quantity_diagnostics: dict[str, dict[str, Any]] = {}
        neutral_blocks: dict[str, dict[str, Any]] = {}
        tasks = _plan_fits(
            quantities=quantities_with_reports,
            reports=reports,
            params=params,
            ancient_cutoff_year=ancient_cutoff_year,
            ci_mass=ci_mass,
            inflation=inflation,
            run_id=run_id,
            computed_at=computed_at,
            counts=counts,
        )
        # Fits run in workers (the two big troop fits side by side, then
        # casualties). Results arrive in task order and only this process writes,
        # each one as soon as it is next in line.
        workers = resolve_workers(params.get("parallel_fits"), 1)
        for task, done in zip(
            tasks,
            map_ordered(_run_fit_task, tasks, max_workers=workers, describe=_describe_task),
            strict=True,
        ):
            if task.kind == "neutral":
                neutral_blocks["troops_neutral"] = _write_neutral(
                    conn, done, params=params, run_id=run_id, processed_root=processed_root
                )
                continue
            quantity = task.quantity
            per_quantity_diagnostics[quantity] = _write_quantity(conn, done, task, counts=counts)
            # Both quantities point at the one shared run id: see the module
            # docstring for why splitting this across two model_runs rows
            # would leave model_convergence and estimates_are_not_stale
            # unable to see both quantities at once.
            run_ids[quantity] = run_id
            diagnostics_by_quantity[quantity] = per_quantity_diagnostics[quantity]

        diagnostics = {
            "worst": _combined_worst(per_quantity_diagnostics),
            **per_quantity_diagnostics,
            **neutral_blocks,
            "troop_span_guard": _span_guard_diagnostics(counts),
        }
        store.complete_model_run(conn, run_id, diagnostics)
        if owns_connection:
            conn.commit()

    report = build_report(
        counts=counts,
        reports=reports,
        diagnostics_by_quantity=diagnostics_by_quantity,
        run_ids=run_ids,
        unlabelled_weight=_UNLABELLED_WEIGHT,
        computed_at=computed_at,
    )
    write_report(report, processed_root=processed_root)

    logger.info("reconcile_complete", run_ids=run_ids, **counts.as_dict())


def run(spec: dict[str, Any], context: StageContext | None = None) -> None:
    """Run the reconcile stage.

    Args:
        spec: The loaded ``agents/reconcile.yaml``, with overrides applied.
        context: Shared services. Without a database connection the stage
            still opens its own (see the module docstring) -- there is no
            path through this stage that does not touch the database, because
            every one of its outputs is a database write.
    """
    ctx = context or StageContext()
    params: dict[str, Any] = spec.get("params") or {}

    processed_root = Path(str(params.get("processed_root", default_processed_root())))
    ancient_cutoff_year = int(params.get("ancient_cutoff_year", 500))
    ci_mass = float(params.get("ci_mass", 0.95))
    model_type = str(params.get("model_type", "source_disagreement"))
    inflation_path = Path(str(params.get("inflation_priors", DEFAULT_PRIORS_PATH)))

    if ctx.db_conn is not None:
        _run_body(
            ctx.db_conn,
            params=params,
            processed_root=processed_root,
            ancient_cutoff_year=ancient_cutoff_year,
            ci_mass=ci_mass,
            model_type=model_type,
            inflation_path=inflation_path,
            owns_connection=False,
        )
        return

    with get_connection() as conn:
        _run_body(
            conn,
            params=params,
            processed_root=processed_root,
            ancient_cutoff_year=ancient_cutoff_year,
            ci_mass=ci_mass,
            model_type=model_type,
            inflation_path=inflation_path,
            owns_connection=True,
        )
