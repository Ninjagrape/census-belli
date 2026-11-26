"""Fitting a set of imputed rounds and pooling them, without writing anything.

The evaluate stage refits the model many times (folds, sensitivity variants).
This is the shared fit-and-pool path: it mirrors the model stage's per-round
sequence (build, sample with retry, thin, reduce) but holds results in memory.
"""

from __future__ import annotations

import time
from collections.abc import Mapping, Sequence
from dataclasses import dataclass, replace
from typing import Any

import numpy as np
import structlog

from pipeline.modelers.aggregation import AggregationConfig, entry_weights
from pipeline.modelers.config import ModelParams
from pipeline.modelers.fitting import FitOutcome, fit_with_retry
from pipeline.modelers.model import (
    PosteriorDraws,
    build_joint_latent_model,
    build_model,
    extract_draws,
)
from pipeline.modelers.pool import combine_rounds
from pipeline.modelers.priors import ModelPriors
from pipeline.modelers.records import ModelDesign
from pipeline.modelers.summarise import (
    PooledFit,
    RoundReduction,
    pool_reductions,
    reduce_draws,
    thin_draws,
)
from pipeline.reconcilers.compiled_sampler import structure_key

__all__ = [
    "FitJob",
    "FitJobResult",
    "JointFit",
    "PooledResult",
    "RoundFit",
    "fit_joint",
    "fit_pooled",
    "repool",
    "run_fit_job",
]

logger = structlog.get_logger()


@dataclass(frozen=True)
class RoundFit:
    """One imputed round's fit.

    Attributes:
        index: Position in the ``x_diffs`` list.
        outcome: The accepted (or last) sampling attempt.
        draws: Draws thinned to ``draws_kept_per_round``; None if the round
            did not converge.
        reduction: WAR reductions of those draws; None if not converged.
        x_diff: The round's fixed ``x_A - x_B``.
    """

    index: int
    outcome: FitOutcome
    draws: PosteriorDraws | None
    reduction: RoundReduction | None
    x_diff: np.ndarray


@dataclass(frozen=True)
class PooledResult:
    """All rounds of one configuration, pooled when every round converged.

    Attributes:
        rounds: One :class:`RoundFit` per round.
        converged: Whether every round met the write thresholds.
        worst: The :func:`pipeline.modelers.pool.combine_rounds` output.
        pooled: The pooled summaries, None unless ``converged``.
    """

    rounds: list[RoundFit]
    converged: bool
    worst: dict[str, Any]
    pooled: PooledFit | None


def fit_pooled(
    design: ModelDesign,
    x_diffs: Sequence[np.ndarray],
    mp: ModelParams,
    *,
    seed: int,
    label: str,
    loglik_weight: np.ndarray | None = None,
    priors: ModelPriors | None = None,
    replacement_percentile: float | None = None,
    battle_weights: Mapping[int, float] | None = None,
    reduce: bool = True,
) -> PooledResult:
    """Fit every round, then pool if all converged.

    Args:
        design: The design.
        x_diffs: One fixed ``x_A - x_B`` vector per imputed round.
        mp: Run parameters.
        seed: Base seed; round ``i`` uses ``seed + i``.
        label: Name for log lines.
        loglik_weight: Optional per-battle likelihood weights (0 holds a
            battle out of training).
        priors: Prior override; defaults to ``mp.priors``.
        replacement_percentile: Override; defaults to ``mp.replacement_percentile``.
        battle_weights: ``battle_id -> aggregation weight`` of the baseline
            design, for a refit variant: it is weighted like the baseline
            (1 for a battle the baseline lacks) instead of re-measuring
            density. None measures the weights from ``design``.
        reduce: False skips the WAR reductions and pooling, for a caller that
            reads only ``worst``, ``converged`` and each round's ``draws``
            (cross-validation); ``reduction`` and ``pooled`` are then None.

    Returns:
        The per-round fits and the pooled summary.
    """
    use_priors = mp.priors if priors is None else priors
    percentile = (
        mp.replacement_percentile if replacement_percentile is None else replacement_percentile
    )
    weights = (
        None
        if battle_weights is None
        else entry_weights(design, mp.aggregation, battle_weights=battle_weights)
    )
    rounds: list[RoundFit] = []
    # One compile per worker per design and priors; rounds swap their pm.Data in.
    compile_key = structure_key("evaluator_pooled", design, use_priors)
    for i, x_diff in enumerate(x_diffs):
        model = build_model(design, x_diff, use_priors, loglik_weight=loglik_weight)
        outcome = fit_with_retry(
            model, mp, seed=seed + i, label=f"{label}_round_{i}", compile_key=compile_key
        )
        draws: PosteriorDraws | None = None
        reduction: RoundReduction | None = None
        if outcome.converged:
            draws = thin_draws(extract_draws(outcome.idata, design), mp.draws_kept_per_round)
            if reduce:
                reduction = reduce_draws(
                    design, draws, x_diff, percentile, mp.aggregation, entry_weight=weights
                )
        rounds.append(RoundFit(i, outcome, draws, reduction, x_diff))
    worst = combine_rounds(
        [r.outcome.worst for r in rounds],
        max_rhat=mp.max_rhat,
        min_ess_bulk=mp.min_ess_bulk,
        max_divergences=mp.max_divergences,
    )
    converged = worst["converged"] == "true"
    pooled = None
    if converged and reduce:
        pooled = pool_reductions(
            design, [r.reduction for r in rounds if r.reduction is not None], mp.rank_by
        )
    logger.info("evaluator_fit_pooled", fit=label, rounds=len(rounds), converged=converged)
    return PooledResult(rounds=rounds, converged=converged, worst=worst, pooled=pooled)


@dataclass(frozen=True)
class FitJob:
    """One :func:`fit_pooled` call as plain data, so a worker process can run it.

    Attributes:
        label: Name for log lines.
        design: The design.
        x_diffs: One fixed ``x_A - x_B`` vector per round.
        mp: Run parameters.
        seed: Base seed (``fit_pooled``'s ``seed``).
        kwargs: Remaining ``fit_pooled`` keywords (``loglik_weight``, ``priors``,
            ``replacement_percentile``, ``battle_weights``).
        strip: Drop each round's posterior trace before returning (set when the
            result crosses a process boundary; the draws are kept).
    """

    label: str
    design: ModelDesign
    x_diffs: Sequence[np.ndarray]
    mp: ModelParams
    seed: int
    kwargs: Mapping[str, Any]
    strip: bool = False


@dataclass(frozen=True)
class FitJobResult:
    """A fit's result, or the error it raised, with its wall time."""

    result: PooledResult | None
    error: str | None
    seconds: float


def run_fit_job(job: FitJob) -> FitJobResult:
    """Run one job without touching the database; an exception becomes ``error``.

    Module-level so a spawned worker can import it. Seeds come from the job,
    exactly as a direct :func:`fit_pooled` call.
    """
    start = time.perf_counter()
    try:
        result = fit_pooled(
            job.design, job.x_diffs, job.mp, seed=job.seed, label=job.label, **job.kwargs
        )
    except Exception as exc:
        return FitJobResult(None, f"{type(exc).__name__}: {exc}", time.perf_counter() - start)
    if job.strip:
        result = replace(
            result, rounds=[replace(r, outcome=r.outcome.stripped()) for r in result.rounds]
        )
    return FitJobResult(result, None, time.perf_counter() - start)


def repool(
    design: ModelDesign,
    rounds: Sequence[RoundFit],
    *,
    replacement_percentile: float,
    rank_by: str,
    war_aggregation: AggregationConfig,
) -> PooledFit:
    """Re-reduce kept draws under a different WAR setting, without refitting.

    Args:
        design: The design.
        rounds: Fitted rounds, each with kept draws.
        replacement_percentile: Replacement-level percentile.
        rank_by: ``total_war`` or ``skill_mean``.
        war_aggregation: The aggregation config to weight totals with.

    Returns:
        The pooled summaries.

    Raises:
        ValueError: If there are no rounds or any round has no draws.
    """
    if not rounds or any(r.draws is None for r in rounds):
        raise ValueError("repool needs at least one round and draws for every round")
    reductions = [
        reduce_draws(design, r.draws, r.x_diff, replacement_percentile, war_aggregation)
        for r in rounds
        if r.draws is not None
    ]
    return pool_reductions(design, reductions, rank_by)


@dataclass(frozen=True)
class JointFit:
    """One joint latent-troops fit.

    Attributes:
        converged: Whether it met the write thresholds.
        worst: ``{max_rhat, min_ess_bulk, divergences}`` of the accepted attempt.
        draws: Thinned draws carrying their own per-draw ``x_diff``; None if
            the fit did not converge.
    """

    converged: bool
    worst: dict[str, Any]
    draws: PosteriorDraws | None


def fit_joint(
    design: ModelDesign,
    obs_mean: np.ndarray,
    obs_sd: np.ndarray,
    mp: ModelParams,
    *,
    seed: int,
    label: str,
    loglik_weight: np.ndarray | None = None,
) -> JointFit:
    """Fit the joint latent-troops model once, with the write rule's retry.

    Args:
        design: The design.
        obs_mean: Observed log-troop mean per side index, NaN where missing.
        obs_sd: Observed log-troop sd per side index, NaN where missing.
        mp: Run parameters; ``joint_sigma_w`` sets the within-battle sd.
        seed: Seed of the first attempt.
        label: Name for log lines.
        loglik_weight: Optional per-battle likelihood weights (0 holds a
            battle's outcome out of training).

    Returns:
        The fit and, if it converged, its thinned draws.
    """
    model = build_joint_latent_model(
        design, obs_mean, obs_sd, mp.joint_sigma_w, mp.priors, loglik_weight=loglik_weight
    )
    outcome = fit_with_retry(
        model,
        mp,
        seed=seed,
        label=label,
        compile_key=structure_key("evaluator_joint", design, mp.priors),
    )
    draws: PosteriorDraws | None = None
    if outcome.converged:
        draws = thin_draws(extract_draws(outcome.idata, design), mp.draws_kept_per_round)
    logger.info("evaluator_fit_joint", fit=label, converged=outcome.converged)
    return JointFit(converged=outcome.converged, worst=outcome.worst, draws=draws)
