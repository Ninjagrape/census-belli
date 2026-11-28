"""
The model stage: a Bayesian ordinal Bradley-Terry model of commander skill,
fitted once per imputed round and pooled, with Wins Above Replacement.

The statistical core is ``pipeline/modelers/``; this module is the stage around
it: loading, the run loop, database writes, files and gates. See
``config/model_default.yaml`` for every parameter and ``agents/model.yaml`` for
the model and its departures from the original spec.

## Flow

1. Load sides and commanders, build the design (exclusion rules and
   counters), read the imputed rounds and refuse them unless they come from the
   latest written impute run of the configured scale (``neutral`` primary,
   ``published`` sensitivity).
2. Prior predictive check on the real design.
3. One fit per round (``bradley_terry_round`` run rows, one retry with a new
   seed and a higher ``target_accept``), WAR computed once per round and
   reduced.
4. One joint latent-troops fit (``bradley_terry_joint_latent``), the
   circularity comparator.
5. Pool (mixture draws, Rubin variance), run the gates.
6. Write rows only if every round converged; the pooled
   ``bradley_terry_hierarchical`` row is created last so it carries the
   highest ``run_id`` that report's gates read. If a round failed, nothing but
   run rows and files is written and that row says ``converged = 'false'``.

## Connection ownership

As in ``pipeline/stages/impute.py``: handed a connection the stage never
commits or rolls back; opening its own, it commits each started ``model_runs``
row before sampling so a failed fit leaves an inspectable incomplete run.
"""

from __future__ import annotations

import math
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import numpy as np
import structlog

from pipeline.db import get_connection
from pipeline.modelers import outputs, store
from pipeline.modelers.aggregation import aggregation_diagnostics, lowest_weight_outside_densest
from pipeline.modelers.checks import CheckResult, PriorPredictive, prior_predictive
from pipeline.modelers.components import (
    ComponentResult,
    career_spans,
    comparison_edges,
    components,
    find_bridges,
)
from pipeline.modelers.config import ModelParams, load_model_params, model_params_digest
from pipeline.modelers.design import (
    build_design,
    camp_measurements,
    outcome_digest,
    structural_hash,
    x_difference,
)
from pipeline.modelers.fitting import FitOutcome, fit_with_retry
from pipeline.modelers.gates import gate_dict, run_gates
from pipeline.modelers.load import (
    ImputedRound,
    check_round_design,
    check_round_provenance,
    fill_camp_log_troops,
    has_multi_side_battle,
    latest_written_imputation_run_id,
    load_battle_types,
    load_general_names,
    load_log_troop_measurements,
    load_side_inputs,
    read_rounds,
    subset_sides,
    warn_round_digests,
)
from pipeline.modelers.model import (
    PosteriorDraws,
    build_joint_latent_model,
    build_model,
    extract_draws,
)
from pipeline.modelers.pool import combine_rounds
from pipeline.modelers.priors import ModelPriors
from pipeline.modelers.records import DesignParams, ModelDesign
from pipeline.modelers.summarise import (
    PooledFit,
    RoundReduction,
    assert_decomposition,
    pool_reductions,
    reduce_draws,
    summarise_single,
    thin_draws,
)
from pipeline.parallel import map_ordered
from pipeline.reconcilers.compiled_sampler import structure_key
from pipeline.stages.base import StageContext

__all__ = ["run"]

logger = structlog.get_logger()

# Read by the orchestrator: this stage commits its own run row before sampling
# so a failed fit stays inspectable, which needs a connection it controls.
OWNS_DB_CONNECTION = True

# Offset of the joint fit's seed from the base seed; rounds use base + index.
JOINT_SEED_OFFSET = 50_000
ROUND_MODEL_TYPE = "bradley_terry_round"
JOINT_MODEL_TYPE = "bradley_terry_joint_latent"
POOLED_MODEL_TYPE = "bradley_terry_hierarchical"
PUBLISHED_SUFFIX = "_published"
# One-sided 95% normal quantile, for the prior gap's q95 (a lognormal).
_Z95 = 1.6449


def _model_type(base: str, scale: str) -> str:
    """The ``model_runs.model_type`` for a run on ``scale``.

    A published-scale run is a sensitivity analysis. Quality gates and report
    select the primary ranking with ``MAX(run_id)`` over the plain pooled
    type, so a suffix keeps a sensitivity run from ever becoming "the latest".
    """
    return base if scale == "neutral" else f"{base}{PUBLISHED_SUFFIX}"


@dataclass
class _RoundResult:
    """One round's run row and, when it converged, its reduction."""

    index: int
    run_id: int
    outcome: FitOutcome
    reduction: RoundReduction | None
    summary: dict[str, Any]


@dataclass
class _JointResult:
    """The joint latent fit's run row and, when it converged, its summaries."""

    run_id: int
    converged: bool
    fit: PooledFit | None
    summary: dict[str, Any]


def _fit_summary(outcome: FitOutcome, draws: PosteriorDraws | None) -> dict[str, Any]:
    """The diagnostics payload shared by round and joint run rows."""
    summary: dict[str, Any] = {
        "worst": outcome.worst,
        "converged": "true" if outcome.converged else "false",
        "attempts": outcome.attempts,
        "retried": len(outcome.attempts) > 1,
    }
    if draws is not None:
        summary["beta_force_mean"] = float(draws.beta_force.mean())
        summary["beta_force_sd"] = float(draws.beta_force.std(ddof=1))
        summary["sigma_skill_mean"] = float(draws.sigma_skill.mean())
        # Report-only: the gap's upper tail is prior-driven when no fitted
        # battle is decisive, so it is logged per fit to watch it drift.
        summary["cutpoints"] = {
            "c1": _quantile_summary(draws.c1),
            "c2": _quantile_summary(draws.c2),
            "gap": _quantile_summary(draws.c2 - draws.c1),
        }
    return summary


def _quantile_summary(values: np.ndarray) -> dict[str, float]:
    """Mean, sd and the 5/50/95% quantiles of one thinned draw vector."""
    q05, q50, q95 = (float(q) for q in np.quantile(values, [0.05, 0.5, 0.95]))
    return {
        "mean": float(values.mean()),
        "sd": float(values.std(ddof=1)) if values.size > 1 else 0.0,
        "q05": q05,
        "q50": q50,
        "q95": q95,
    }


def _begin(conn: Any, owns_connection: bool, **kwargs: Any) -> int:
    """Insert a run row, durable before sampling when the stage owns the connection."""
    run_id = store.start_run(conn, **kwargs)
    if owns_connection:
        conn.commit()
    return run_id


@dataclass(frozen=True)
class _RoundTask:
    """One round's fit as plain data (a worker rebuilds the model from these arrays)."""

    index: int
    design: ModelDesign
    x_diff: np.ndarray
    mp: ModelParams
    keep_draws: bool


@dataclass(frozen=True)
class _JointTask:
    """The joint comparator's fit as plain data."""

    design: ModelDesign
    obs_mean: np.ndarray
    obs_sd: np.ndarray
    mp: ModelParams


@dataclass(frozen=True)
class _RoundDone:
    """A worker's round result: no trace, only what the parent uses.

    ``draws`` is set only for the representative round (``keep_draws``), which
    the posterior predictive check needs.
    """

    outcome: FitOutcome
    reduction: RoundReduction | None
    draws: PosteriorDraws | None
    summary: dict[str, Any]


@dataclass(frozen=True)
class _JointDone:
    """A worker's joint result; ``error`` is set instead when the fit raised."""

    outcome: FitOutcome | None
    fit: PooledFit | None
    summary: dict[str, Any] | None
    error: str | None = None
    error_type: str | None = None


def _describe_task(task: _RoundTask | _JointTask) -> str:
    return f"model round {task.index}" if isinstance(task, _RoundTask) else "model joint fit"


def _run_round_task(task: _RoundTask) -> _RoundDone:
    """Fit and reduce one round. Touches no database; seeds as the sequential code."""
    mp, design = task.mp, task.design
    model = build_model(design, task.x_diff, mp.priors)
    outcome = fit_with_retry(
        model,
        mp,
        seed=mp.sampler.random_seed + task.index,
        label=f"round_{task.index}",
        # One compile per worker: later rounds of this design swap x_diff in.
        compile_key=structure_key("model_round", design, mp.priors),
    )
    reduction: RoundReduction | None = None
    draws: PosteriorDraws | None = None
    if outcome.converged:
        draws = thin_draws(extract_draws(outcome.idata, design), mp.draws_kept_per_round)
        reduction = reduce_draws(
            design, draws, task.x_diff, mp.replacement_percentile, mp.aggregation
        )
    summary = {"round": task.index, **_fit_summary(outcome, draws)}
    return _RoundDone(outcome.stripped(), reduction, draws if task.keep_draws else None, summary)


def _beta_force_mcse(beta_force: np.ndarray) -> float | None:
    """Monte Carlo error of the mean of the thinned ``beta_force`` draws.

    The joint gate compares ``beta_joint_mean``, the mean of the thinned draws,
    so the error must be of that same mean. The full trace would understate it
    by the thinning factor. None when fewer than 4 draws or not finite.
    """
    import arviz as az  # noqa: PLC0415 - deferred like the other arviz users

    x = np.asarray(beta_force, dtype=float).reshape(-1)
    if x.size < 4:
        return None
    try:
        # arviz returns a length-1 array for one chain; take the scalar explicitly.
        value = float(np.asarray(az.mcse(x[None, :], method="mean")).reshape(-1)[0])
    except Exception as exc:  # report-only field: never lose the joint fit over it
        logger.warning("joint_beta_force_mcse_failed", error=str(exc))
        return None
    return value if np.isfinite(value) else None


def _run_joint_task(task: _JointTask) -> _JointDone:
    """Fit the comparator, degrading to an ``error`` result if it raises.

    Every round converging is not known yet when this runs, and losing the whole
    ranking to an error in a secondary check would be the wrong trade; the
    parent logs the failure and the circularity gate reports the comparison did
    not run.
    """
    mp, design = task.mp, task.design
    try:
        model = build_joint_latent_model(
            design, task.obs_mean, task.obs_sd, mp.joint_sigma_w, mp.priors
        )
        outcome = fit_with_retry(
            model, mp, seed=mp.sampler.random_seed + JOINT_SEED_OFFSET, label="joint"
        )
        fit: PooledFit | None = None
        draws: PosteriorDraws | None = None
        if outcome.converged:
            draws = thin_draws(extract_draws(outcome.idata, design), mp.draws_kept_per_round)
            reduction = reduce_draws(design, draws, None, mp.replacement_percentile, mp.aggregation)
            fit = summarise_single(design, reduction, mp.rank_by)
        summary = _fit_summary(outcome, draws)
        summary["beta_force_mcse"] = None if draws is None else _beta_force_mcse(draws.beta_force)
        return _JointDone(outcome.stripped(), fit, summary)
    except Exception as exc:
        return _JointDone(None, None, None, str(exc), type(exc).__name__)


def _run_model_task(task: _RoundTask | _JointTask) -> _RoundDone | _JointDone:
    """Worker entry point: dispatch on the task type."""
    return _run_round_task(task) if isinstance(task, _RoundTask) else _run_joint_task(task)


def _joint_inputs(conn: Any, design: ModelDesign) -> tuple[np.ndarray, np.ndarray]:
    """Measured log-troop mean and sd per side index (NaN where unmeasured)."""
    return camp_measurements(design, load_log_troop_measurements(conn))


def _prepare_joint(
    conn: Any,
    *,
    owns_connection: bool,
    mp: ModelParams,
    design: ModelDesign,
    imputation_run_id: int,
) -> tuple[int, _JointTask] | None:
    """Load the comparator's inputs and create its run row, in the parent.

    Degrades to None if either raises, as the comparator always has: the
    failure is logged and the circularity gate reports that the comparison did
    not run.
    """
    try:
        obs_mean, obs_sd = _joint_inputs(conn, design)
        run_id = _begin(
            conn,
            owns_connection,
            model_type=_model_type(JOINT_MODEL_TYPE, mp.scale),
            run_name=f"bt_joint_latent_{mp.scale}_imputation{imputation_run_id}",
            config={
                "scale": mp.scale,
                "imputation_run_id": imputation_run_id,
                "sigma_w": mp.joint_sigma_w,
            },
        )
    except Exception as exc:
        _log_joint_failure(conn, owns_connection, str(exc), type(exc).__name__)
        return None
    return run_id, _JointTask(design, obs_mean, obs_sd, mp)


def _log_joint_failure(conn: Any, owns_connection: bool, error: str, error_type: str) -> None:
    logger.error(
        "model_joint_fit_failed",
        error=error,
        error_type=error_type,
        hint="continuing without the circularity comparator",
    )
    if owns_connection:
        conn.rollback()


def _fit_rounds(
    conn: Any,
    *,
    owns_connection: bool,
    mp: ModelParams,
    design: ModelDesign,
    rounds: list[ImputedRound],
    x_diffs: list[np.ndarray],
    imputation_run_id: int,
) -> tuple[list[_RoundResult], tuple[PosteriorDraws, np.ndarray] | None, _JointResult | None]:
    """Fit every round, and the joint comparator beside them, in worker processes.

    Run rows are created here, in the parent, before dispatch (the rounds first,
    then the joint, so run ids are the sequential ones); every fit then runs in
    a worker from plain arrays and each result completes its row here, in task
    order, while later fits still run. Only this process touches the database.

    The joint fit starts alongside the rounds instead of after them, so it is
    wasted when a round fails to converge (its row is still completed, but it
    is not used).

    Returns:
        The per-round results, the thinned draws of the representative round
        (the middle one by position; rounds are exchangeable draws, so any
        round is as representative as any other) with its ``x_diff`` for the
        posterior predictive check (None if that round failed), and the joint
        comparator's result (None if disabled or it failed).
    """
    representative = len(rounds) // 2
    run_ids = [
        _begin(
            conn,
            owns_connection,
            model_type=_model_type(ROUND_MODEL_TYPE, mp.scale),
            run_name=f"bt_round_{rnd.index}_{mp.scale}_imputation{imputation_run_id}",
            config={
                "round": rnd.index,
                "scale": mp.scale,
                "imputation_run_id": imputation_run_id,
            },
            imputation_set=rnd.index,
        )
        for rnd in rounds
    ]
    round_tasks = [
        _RoundTask(rnd.index, design, x_diff, mp, keep_draws=position == representative)
        for position, (rnd, x_diff) in enumerate(zip(rounds, x_diffs, strict=True))
    ]
    joint_prep = (
        _prepare_joint(
            conn,
            owns_connection=owns_connection,
            mp=mp,
            design=design,
            imputation_run_id=imputation_run_id,
        )
        if mp.joint_latent
        else None
    )
    tasks: list[_RoundTask | _JointTask] = list(round_tasks)
    if joint_prep is not None:
        # First when parallel, so the long comparator overlaps the rounds; last
        # when inline, which is the sequential order.
        if mp.parallel_fits > 1:
            tasks.insert(0, joint_prep[1])
        else:
            tasks.append(joint_prep[1])

    results: list[_RoundResult] = []
    kept: tuple[PosteriorDraws, np.ndarray] | None = None
    joint: _JointResult | None = None
    for task, done in zip(
        tasks,
        map_ordered(_run_model_task, tasks, max_workers=mp.parallel_fits, describe=_describe_task),
        strict=True,
    ):
        if isinstance(done, _JointDone):
            assert joint_prep is not None
            joint = _complete_joint(conn, owns_connection, joint_prep[0], done)
            continue
        assert isinstance(task, _RoundTask)
        run_id = run_ids[len(results)]
        if task.keep_draws and done.draws is not None:
            kept = (done.draws, task.x_diff)
        store.complete_run(conn, run_id, done.summary)
        if owns_connection:
            conn.commit()
        logger.info(
            "model_round_fitted", round=task.index, run_id=run_id, converged=done.outcome.converged
        )
        results.append(_RoundResult(task.index, run_id, done.outcome, done.reduction, done.summary))
    return results, kept, joint


def _complete_joint(
    conn: Any, owns_connection: bool, run_id: int, done: _JointDone
) -> _JointResult | None:
    """Complete the comparator's run row, or log its failure (row left incomplete)."""
    if done.outcome is None or done.summary is None:
        _log_joint_failure(conn, owns_connection, done.error or "", done.error_type or "")
        return None
    store.complete_run(conn, run_id, done.summary)
    if owns_connection:
        conn.commit()
    return _JointResult(run_id, done.outcome.converged, done.fit, done.summary)


def _type_counts(design: ModelDesign, types: dict[int, str | None]) -> dict[str, int]:
    """Included battles of the types that share the land-battle parameters."""
    included = [types.get(int(b)) for b in design.battle_ids]
    return {
        "battles_included_naval": sum(t == "naval" for t in included),
        "battles_included_aerial": sum(t == "aerial" for t in included),
    }


def _estimate_rows(design: ModelDesign, fit: PooledFit) -> list[store.SkillEstimateRow]:
    """One ``general_skill_estimates`` row per credited general."""
    # Unweighted on purpose: per-battle quality independent of the aggregation,
    # so war_per_battle * n_battles is not total_war once weights are below 1.
    # Under method none it equals the pre-aggregation value up to float
    # summation order (~1e-15).
    unweighted = np.zeros(design.n_generals)
    np.add.at(unweighted, design.cmd_general, fit.entry_xwar)
    per_battle = unweighted / np.maximum(design.n_included_battles, 1)
    return [
        store.SkillEstimateRow(
            general_id=int(design.general_ids[g]),
            skill_mean=float(fit.skill_mean[g]),
            skill_median=float(fit.skill_median[g]),
            skill_sd=float(fit.skill_sd[g]),
            skill_ci_lo=float(fit.ci95_lo[g]),
            skill_ci_hi=float(fit.ci95_hi[g]),
            skill_ci90_lo=float(fit.ci90_lo[g]),
            skill_ci90_hi=float(fit.ci90_hi[g]),
            total_war=float(fit.war_mean[g]),
            war_per_battle=float(per_battle[g]),
            war_sd=float(fit.war_sd[g]),
            war_ci_lo=float(fit.war_ci_lo[g]),
            war_ci_hi=float(fit.war_ci_hi[g]),
            p_above_next_rank=(
                None if np.isnan(fit.p_above_next_rank[g]) else float(fit.p_above_next_rank[g])
            ),
            n_battles=int(design.n_included_battles[g]),
            rank=int(fit.rank[g]),
        )
        for g in range(design.n_generals)
    ]


def _detail_rows(design: ModelDesign, fit: PooledFit) -> list[store.WarDetailRow]:
    """One ``battle_war_details`` row per commander entry."""
    y = np.empty(design.n_sides)
    y[design.side_a] = design.y_a
    y[design.side_b] = 1.0 - design.y_a
    weight = np.ones(design.cmd_side.shape[0]) if fit.entry_weight is None else fit.entry_weight
    return [
        store.WarDetailRow(
            battle_id=int(design.battle_ids[side // 2]),
            general_id=int(design.general_ids[general]),
            war_contribution=float(fit.entry_xwar[e]),
            win_prob_model=float(fit.e_model[side]),
            win_prob_baseline=float(fit.e_rep[side]),
            actual_outcome=float(y[side]),
            attribution_weight=float(design.cmd_weight[e]),
            aggregation_weight=float(weight[e]),
        )
        for e, (side, general) in enumerate(zip(design.cmd_side, design.cmd_general, strict=True))
    ]


def _components_payload(
    design: ModelDesign, comp: ComponentResult, spans: np.ndarray
) -> dict[str, Any]:
    """The component listing: sizes, bridge edges, per-general component."""
    ids = design.general_ids
    bridges = find_bridges(design.n_generals, comparison_edges(design))
    return {
        "n_components": comp.n_components,
        "sizes": comp.sizes,
        "largest_share": comp.largest_share,
        "component_of_general": {
            int(g): int(c) for g, c in zip(ids, comp.component_id, strict=True)
        },
        "bridge_edges": [[int(ids[u]), int(ids[v])] for u, v in bridges],
        "career_spans": {
            int(g): {"first": s[0], "last": s[1], "span": s[2]}
            for g, s in zip(ids, spans, strict=True)
        },
    }


def _per_general_columns(
    design: ModelDesign,
    fit: PooledFit,
    comp: ComponentResult,
    spans: np.ndarray,
    names: dict[int, str],
) -> dict[str, Any]:
    """The Rubin table per general, as CSV columns."""
    ids = [int(g) for g in design.general_ids]
    return {
        "general_id": ids,
        "name": [names.get(g, "") for g in ids],
        "component_id": comp.component_id,
        "n_battles": design.n_included_battles,
        "effective_battles": design.effective_battles,
        "n_uncredited_battles": design.n_uncredited_battles,
        "n_excluded_multi_side": design.n_excluded_multi_side,
        "first_year": spans[:, 0],
        "last_year": spans[:, 1],
        "span_years": spans[:, 2],
        "skill_mean": fit.skill_mean,
        "skill_median": fit.skill_median,
        "skill_sd_sqrt_T": fit.skill_sd,
        "skill_ci95_lo": fit.ci95_lo,
        "skill_ci95_hi": fit.ci95_hi,
        "skill_within": fit.skill_within,
        "skill_between": fit.skill_between,
        "skill_fmi": fit.skill_fmi,
        "total_xwar": fit.war_mean,
        "xwar_sd_sqrt_T": fit.war_sd,
        "xwar_fmi": fit.war_fmi,
        "xwar_ci95_lo": fit.war_ci_lo,
        "xwar_ci95_hi": fit.war_ci_hi,
        "p_above_next_rank": fit.p_above_next_rank,
        # Density-weighted total; entry_realised_war_mean in _draws_arrays is the
        # unweighted per-entry array.
        "realised_war_mean": fit.realised_mean,
        "rank": fit.rank,
    }


def _draws_arrays(design: ModelDesign, fit: PooledFit) -> dict[str, np.ndarray]:
    """What evaluate needs from the pooled fit."""
    return {
        "skill_draws": fit.skill_draws.astype(np.float32),
        "war_draws": fit.war_draws.astype(np.float32),
        "general_ids": design.general_ids,
        "entry_xwar_mean": fit.entry_xwar,
        "entry_realised_war_mean": fit.entry_realised,  # unweighted, per entry
        "cmd_side": design.cmd_side,
        "cmd_general": design.cmd_general,
        "cmd_weight": design.cmd_weight,
        "battle_ids": design.battle_ids,
        "side_ids": design.side_ids,
        "e_model_mean": fit.e_model,
        "e_rep_mean": fit.e_rep,
        "x_diff_median": fit.x_diff,
        **_within_war_arrays(fit),
    }


def _within_war_arrays(fit: PooledFit) -> dict[str, np.ndarray]:
    """Per-entry weights and per-(general, war) pair draws, for the report."""
    out: dict[str, np.ndarray] = {}
    if fit.entry_weight is not None:
        out["entry_weight"] = fit.entry_weight
    ww = fit.within_war
    if ww is not None:
        out["pair_general"] = ww.pair_general
        out["pair_war"] = ww.pair_war
        out["pair_draws"] = ww.draws.astype(np.float32)
        out["pair_mean"] = ww.mean
    return out


def _aggregation_summary(
    design: ModelDesign, mp: ModelParams, comp: ComponentResult, pooled: PooledFit | None
) -> dict[str, Any] | None:
    """Weight distribution and the generals outside the densest component with the lowest weight."""
    if pooled is None or pooled.entry_weight is None:
        return None
    summary = aggregation_diagnostics(design, mp.aggregation, pooled.entry_weight)
    summary["lowest_weight_outside_densest_component"] = lowest_weight_outside_densest(
        design, pooled.entry_weight, comp.component_id
    )
    return summary


def _rubin_summary(fit: PooledFit) -> dict[str, Any]:
    """Headline Rubin numbers for the pooled diagnostics."""
    return {
        "skill_fmi_max": float(fit.skill_fmi.max()) if fit.skill_fmi.size else 0.0,
        "skill_fmi_median": float(np.median(fit.skill_fmi)) if fit.skill_fmi.size else 0.0,
        "xwar_fmi_max": float(fit.war_fmi.max()) if fit.war_fmi.size else 0.0,
        "beta_force": {
            "mean": fit.beta_force_mean,
            "sd_sqrt_T": fit.beta_force_sd,
            "fmi": fit.beta_force_fmi,
        },
    }


def _prior_summary(pp: PriorPredictive) -> dict[str, Any]:
    return {
        "category_freq": pp.category_freq,
        "median_abs_win_dev": pp.median_abs_win_dev,
        "skill_gap_p99": pp.skill_gap_p99,
        "win_prob_quantiles": pp.win_prob_quantiles,
    }


def _defender_term_summary(
    design: ModelDesign, params: DesignParams, pooled: PooledFit | None
) -> dict[str, Any]:
    """Whether the defender term is in the model, the counts behind it, and beta_def.

    ``beta_def`` is Rubin-pooled over rounds; ``corr_with_mu_unknown`` is the
    correlation of its pooled draws with ``mu_unknown``.
    """
    summary: dict[str, Any] = {
        "status": "used" if design.defender_term_used else "omitted_below_threshold",
        "battles_with_known_opposite_flags": design.counts.defender_battles_known,
        "pairs_both_stated": design.counts.defender_pairs_both_stated,
        "pairs_filled": design.counts.defender_pairs_filled,
        "min_defender_battles": params.min_defender_battles,
    }
    if pooled is not None and "beta_def" in pooled.term_summaries:
        summary["beta_def"] = pooled.term_summaries["beta_def"]
    return summary


def _pooled_term_summaries(pooled: PooledFit) -> dict[str, dict[str, float]]:
    """Pooled mean, sd, 2.5/97.5% quantiles and fmi of beta_def and every mu_* term.

    Written so drift in the attribution levels can be compared between refits;
    read ``mu_*`` against ``mean_named_skill``.
    """
    return {
        name: summary
        for name, summary in pooled.term_summaries.items()
        if name == "beta_def" or name.startswith("mu_")
    }


def _cutpoint_summary(pooled: PooledFit, priors: ModelPriors) -> dict[str, Any]:
    """Pooled c1, c2 and gap against the gap's prior (report-only).

    The gap, not c2, is compared with the prior: c2's prior also carries c1's,
    so a c2 quantile is not a clean read of what the data added. With no fitted
    battle decisive the gap's upper tail is prior-driven, and a ratio near 1
    says the data did not pull it in.
    """
    terms = {name: pooled.term_summaries.get(name) for name in ("c1", "c2", "gap")}
    gap = terms["gap"]
    prior_q95 = math.exp(priors.log_gap_mu + _Z95 * priors.log_gap_sd)
    return {
        **terms,
        "gap_prior": {"q50": math.exp(priors.log_gap_mu), "q95": prior_q95},
        "gap_q95_ratio": None if gap is None else gap["q95"] / prior_q95,
    }


def _mu_convergence(reference: dict[str, Any] | None) -> dict[str, Any]:
    """Per mu_* variable, its worst-round max rhat and min bulk ESS.

    A subset of ``worst_reference``, reported here for the attribution terms
    and not gated separately.
    """
    return {k: v for k, v in (reference or {}).items() if k.startswith("mu_")}


def _force_group_summary(
    design: ModelDesign, params: DesignParams, pooled: PooledFit | None
) -> dict[str, Any]:
    """Whether the water/air force slope is separate, the count behind it, and its fit.

    ``beta_force`` (reported under ``rubin``) is the land slope;
    ``beta_water_air`` is land plus ``delta_water_air``. Both are Rubin-pooled.
    """
    summary: dict[str, Any] = {
        "status": "water_air_separate" if design.n_force_groups > 1 else "single_slope",
        "battles_water_air": design.counts.battles_water_air,
        "min_battles_per_force_group": params.min_battles_per_force_group,
    }
    if pooled is not None:
        for name in ("beta_water_air", "delta_water_air"):
            if name in pooled.term_summaries:
                summary[name] = pooled.term_summaries[name]
    return summary


def _pooled_diagnostics(
    *,
    design: ModelDesign,
    comp: ComponentResult,
    combined: dict[str, Any],
    rounds: list[_RoundResult],
    imputation_run_id: int,
    scale: str,
    joint: _JointResult | None,
    pp: PriorPredictive,
    pooled: PooledFit | None,
    gates: list[CheckResult],
    decomposition: float | None,
    directory: Path,
    type_counts: dict[str, int],
    design_params: DesignParams,
    aggregation: dict[str, Any] | None,
    priors: ModelPriors,
) -> dict[str, Any]:
    """The pooled ``model_runs.diagnostics`` payload."""
    circ = next((g for g in gates if g.name == "circularity_check"), None)
    return {
        "worst": combined["worst"],
        "worst_reference": combined.get("reference"),
        "converged": combined["converged"],
        "rounds_failed": combined["rounds_failed"],
        "rounds": [r.summary for r in rounds],
        "n_rounds": len(rounds),
        "estimates_written": pooled is not None,
        "imputation_run_id": imputation_run_id,
        "scale": scale,
        "joint_run_id": None if joint is None else joint.run_id,
        "joint_converged": None if joint is None else joint.converged,
        "counts": {**design.counts.as_dict(), **type_counts},
        "components": {
            "n_components": comp.n_components,
            "largest_share": comp.largest_share,
            "sizes_top10": comp.sizes[:10],
        },
        "defender_term": _defender_term_summary(design, design_params, pooled),
        "pooled_terms": None if pooled is None else _pooled_term_summaries(pooled),
        "cutpoints": None if pooled is None else _cutpoint_summary(pooled, priors),
        "mean_named_skill": None if pooled is None else pooled.mean_named_skill,
        "mu_convergence": _mu_convergence(combined.get("reference")),
        "force_groups": _force_group_summary(design, design_params, pooled),
        "prior_predictive": _prior_summary(pp),
        "rubin": None if pooled is None else _rubin_summary(pooled),
        "circularity": None if circ is None else circ.details,
        "gates": {g.name: g.passed for g in gates},
        "decomposition_max_abs_diff": decomposition,
        "war_aggregation": aggregation,
        "diagnostics_dir": str(directory),
    }


def _write_pooled(
    conn: Any,
    *,
    run_id: int,
    design: ModelDesign,
    pooled: PooledFit,
    joint: _JointResult | None,
) -> None:
    """Insert the pooled run's estimates and details, and the joint run's estimates."""
    store.write_skill_estimates(conn, run_id, _estimate_rows(design, pooled))
    store.write_war_details(conn, run_id, _detail_rows(design, pooled))
    if joint is not None and joint.fit is not None:
        store.write_skill_estimates(conn, joint.run_id, _estimate_rows(design, joint.fit))


def _round_x_diffs(design: ModelDesign, rounds: list[ImputedRound]) -> list[np.ndarray]:
    """``x_A - x_B`` per round, naming the round when a side is missing."""
    out: list[np.ndarray] = []
    for rnd in rounds:
        try:
            out.append(x_difference(design, rnd.log_troops))
        except ValueError as exc:
            raise ValueError(
                f"imputed round {rnd.index} is incomplete: {exc}. Rounds are complete by "
                "construction, so the files do not match this database; re-run impute."
            ) from exc
    return out


def _run_body(
    conn: Any,
    *,
    spec_params: dict[str, Any],
    ctx: StageContext,
    owns_connection: bool,
) -> None:
    """Run the whole stage against an open connection.

    Args:
        conn: An open database connection.
        spec_params: The spec's ``params`` mapping.
        ctx: Stage context (``limit`` and ``dry_run`` are honoured).
        owns_connection: Whether this stage opened ``conn`` itself.
    """
    mp = load_model_params(spec_params)
    sides = subset_sides(load_side_inputs(conn), ctx.limit)
    if not sides:
        logger.warning("model_no_sides", hint="no battle_sides rows; writing nothing")
        return
    # Camp credit shares need the imputed rounds, so they are read first when
    # a 3+ side battle exists; otherwise the empty-design exit below stays cheap.
    rounds: list[ImputedRound] | None = None
    if has_multi_side_battle(sides):
        rounds = read_rounds(Path(mp.imputed_root), mp.scale, mp.max_rounds)
        sides = fill_camp_log_troops(sides, rounds)
    design = build_design(sides, mp.design)
    logger.info("model_design_built", n_generals=design.n_generals, **design.counts.as_dict())
    if design.n_battles == 0:
        logger.warning(
            "model_no_included_battles", hint="every battle was excluded; writing nothing"
        )
        return

    if rounds is None:
        rounds = read_rounds(Path(mp.imputed_root), mp.scale, mp.max_rounds)
    imputation_run_id = check_round_provenance(
        rounds, latest_written_imputation_run_id(conn, mp.scale)
    )
    check_round_design(rounds, structural_hash(design))
    warn_round_digests(rounds, outcome_digest(design), model_params_digest(mp))
    x_diffs = _round_x_diffs(design, rounds)
    if ctx.dry_run:
        logger.info("model_dry_run", n_rounds=len(rounds), imputation_run_id=imputation_run_id)
        return

    pp = prior_predictive(
        design,
        np.median(np.stack(x_diffs), axis=0),
        mp.priors,
        n_draws=mp.prior_draws,
        n_pairs=mp.prior_pairs,
        seed=mp.prior_seed,
    )
    results, kept, joint_fit = _fit_rounds(
        conn,
        owns_connection=owns_connection,
        mp=mp,
        design=design,
        rounds=rounds,
        x_diffs=x_diffs,
        imputation_run_id=imputation_run_id,
    )
    combined = combine_rounds(
        [r.outcome.worst for r in results],
        max_rhat=mp.max_rhat,
        min_ess_bulk=mp.min_ess_bulk,
        max_divergences=mp.max_divergences,
    )
    all_converged = combined["converged"] == "true"
    comp = components(design)
    spans = career_spans(design)

    joint: _JointResult | None = None
    pooled: PooledFit | None = None
    gates: list[CheckResult] = []
    decomposition: float | None = None
    if all_converged:
        pooled = pool_reductions(
            design, [r.reduction for r in results if r.reduction is not None], mp.rank_by
        )
        decomposition = assert_decomposition(design, pooled)
        # Only a comparator that ran alongside fully converged rounds is used.
        joint = joint_fit
        assert kept is not None  # the representative round converged with the rest
        gates = run_gates(
            design=design,
            components=comp,
            spans=spans,
            pooled=pooled,
            joint=None if joint is None else joint.fit,
            joint_beta_mcse=None if joint is None else joint.summary.get("beta_force_mcse"),
            prior_pp=pp,
            ppc_draws=kept[0],
            ppc_x_diff=kept[1],
            params=mp.gates,
        )
        for gate in gates:
            if not gate.passed:
                logger.warning("model_gate_failed", gate=gate.name, message=gate.message)
    else:
        logger.error(
            "model_not_written",
            rounds_failed=combined["rounds_failed"],
            worst=combined["worst"],
            hint="no estimates written; see the convergence gate",
        )

    _finish(
        conn,
        owns_connection=owns_connection,
        mp=mp,
        design=design,
        comp=comp,
        spans=spans,
        combined=combined,
        results=results,
        imputation_run_id=imputation_run_id,
        joint=joint,
        pp=pp,
        pooled=pooled,
        gates=gates,
        decomposition=decomposition,
        type_counts=_type_counts(design, load_battle_types(conn)),
    )


def _finish(
    conn: Any,
    *,
    owns_connection: bool,
    mp: ModelParams,
    design: ModelDesign,
    comp: ComponentResult,
    spans: np.ndarray,
    combined: dict[str, Any],
    results: list[_RoundResult],
    imputation_run_id: int,
    joint: _JointResult | None,
    pp: PriorPredictive,
    pooled: PooledFit | None,
    gates: list[CheckResult],
    decomposition: float | None,
    type_counts: dict[str, int],
) -> None:
    """Create the pooled run row last, write rows and files, then complete it."""
    aggregation = _aggregation_summary(design, mp, comp, pooled)
    if aggregation is not None:
        logger.info(
            "model_war_aggregation",
            **{
                k: v
                for k, v in aggregation.items()
                if k != "lowest_weight_outside_densest_component"
            },
        )
        logger.info(
            "model_lowest_weight_outside_densest",
            generals=aggregation["lowest_weight_outside_densest_component"],
        )
    config = {
        **mp.raw,
        "war_aggregation": mp.aggregation.as_dict(),
        "scale": mp.scale,
        "pooled_round_run_ids": [r.run_id for r in results],
        "joint_run_id": None if joint is None else joint.run_id,
        "imputation_run_id": imputation_run_id,
    }
    pooled_id = _begin(
        conn,
        owns_connection,
        model_type=_model_type(POOLED_MODEL_TYPE, mp.scale),
        run_name=f"bt_pooled_{mp.scale}_imputation{imputation_run_id}",
        config=config,
    )
    directory = outputs.run_directory(Path(mp.diagnostics_root), pooled_id)
    outputs.write_json(directory / "rounds_summary.json", [r.summary for r in results])
    if pooled is not None:
        _write_pooled(conn, run_id=pooled_id, design=design, pooled=pooled, joint=joint)
        names = load_general_names(conn)
        outputs.write_columns_csv(
            directory / "rubin_per_general.csv",
            _per_general_columns(design, pooled, comp, spans, names),
        )
        if joint is not None and joint.fit is not None:
            outputs.write_columns_csv(
                directory / outputs.JOINT_RANKS_NAME,
                outputs.joint_rank_columns(design.general_ids, pooled.score, joint.fit.score),
            )
        outputs.write_json(directory / "components.json", _components_payload(design, comp, spans))
        outputs.write_draws_npz(directory / "pooled_draws.npz", _draws_arrays(design, pooled))
    outputs.write_gate_report(
        directory,
        run_id=pooled_id,
        estimates_written=pooled is not None,
        gates=[gate_dict(g) for g in gates],
    )
    store.complete_run(
        conn,
        pooled_id,
        _pooled_diagnostics(
            design=design,
            comp=comp,
            combined=combined,
            rounds=results,
            imputation_run_id=imputation_run_id,
            scale=mp.scale,
            joint=joint,
            pp=pp,
            pooled=pooled,
            gates=gates,
            decomposition=decomposition,
            directory=directory,
            type_counts=type_counts,
            design_params=mp.design,
            aggregation=aggregation,
            priors=mp.priors,
        ),
    )
    if owns_connection:
        conn.commit()
    logger.info(
        "model_complete",
        run_id=pooled_id,
        converged=combined["converged"],
        n_rounds=len(results),
        n_generals=design.n_generals,
    )


def run(spec: dict[str, Any], context: StageContext | None = None) -> None:
    """Run the model stage.

    Args:
        spec: The loaded ``agents/model.yaml``, with overrides applied.
        context: Shared services. Without a connection the stage opens its own:
            every input is derived from the database.
    """
    ctx = context or StageContext()
    params: dict[str, Any] = spec.get("params") or {}

    if ctx.db_conn is not None:
        _run_body(ctx.db_conn, spec_params=params, ctx=ctx, owns_connection=False)
        return

    with get_connection() as conn:
        _run_body(conn, spec_params=params, ctx=ctx, owns_connection=True)
