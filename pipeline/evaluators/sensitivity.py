"""Sensitivity analysis: a baseline refit and every declared variant."""

from __future__ import annotations

import dataclasses
import time
from collections.abc import Callable, Mapping, Sequence
from dataclasses import dataclass
from math import sqrt
from typing import Any

import numpy as np
import structlog

from pipeline.evaluators.compare import rank_comparison
from pipeline.evaluators.config import EvaluateParams
from pipeline.evaluators.fit import FitJob, FitJobResult, PooledResult, repool, run_fit_job
from pipeline.evaluators.target import PublishedRun, round_x_diffs
from pipeline.evaluators.variants import (
    NotEvaluableError,
    VariantSpec,
    aggregation_override,
    apply_battle_filter,
    apply_side_transform,
    collapse_three_level,
    designs_equivalent,
    fill_weak_slopes,
    g_unlabelled_sd,
    g_unlabelled_slopes,
    observed_only_x_diff,
    prior_overrides,
    shift_rounds,
)
from pipeline.imputers.likelihood import NeutralDraws
from pipeline.imputers.priors import load_priors
from pipeline.modelers.aggregation import AggregationConfig, battle_weight_map
from pipeline.modelers.config import ModelParams
from pipeline.modelers.design import build_design
from pipeline.modelers.load import ImputedRound
from pipeline.modelers.pool import rank_descending
from pipeline.modelers.records import DesignParams, ModelDesign, SideInput
from pipeline.modelers.summarise import PooledFit, resolve_weights
from pipeline.parallel import map_ordered

__all__ = [
    "RankTable",
    "SensitivityInputs",
    "SensitivityResult",
    "VariantResult",
    "run_sensitivity",
]

logger = structlog.get_logger()

# Every sensitivity fit shares this seed, so a difference between a variant
# and the baseline is the variant's, not Monte Carlo's.
SENSITIVITY_SEED_OFFSET = 500_000
# The noise-floor refit repeats the baseline under this extra seed offset.
NOISE_FLOOR_SEED_OFFSET = 50_000
# Companion of observed_only: same battles, imputed x_diff.
IMPUTED_SUBSET_NAME = "observed_only_imputed_subset"
OBSERVED_ONLY_NAME = "observed_only"
STATUS_OK = "ok"
STATUS_NO_OP = "no_op"
STATUS_NOT_EVALUABLE = "not_evaluable"
STATUS_NOT_CONVERGED = "not_converged"
STATUS_ERROR = "error"


@dataclass(frozen=True)
class RankTable:
    """A scored ranking over a set of generals.

    Attributes:
        ids: Raw general ids.
        score: Ranking score (higher is better).
        skill_mean: Pooled posterior mean skill.
        rank: Rank by score, 1 is best.
    """

    ids: np.ndarray
    score: np.ndarray
    skill_mean: np.ndarray
    rank: np.ndarray

    @classmethod
    def of(cls, ids: np.ndarray, score: np.ndarray, skill_mean: np.ndarray) -> RankTable:
        """Build a table, ranking by ``score``."""
        return cls(ids, score, skill_mean, rank_descending(ids, score))


@dataclass(frozen=True)
class SensitivityInputs:
    """Everything the sensitivity fits start from.

    Attributes:
        design: The baseline design.
        sides: The sides the design was built from (after ``--limit``).
        rounds: Imputed rounds, in order.
        x_diffs: ``x_A - x_B`` of every round for ``design``.
        mp: Model parameters.
        params: Evaluate parameters.
        measured: ``(obs_mean, obs_sd)`` per side index.
        load_quality: Loads ``battle_id -> data_quality_score``; called only
            by a variant that needs it, inside that variant's error handling.
        published: The published run.
        load_neutral: Loads reconcile's neutral draws for the ``g_unlabelled``
            variants; raises :class:`NotEvaluableError` (with the reason) when
            the file is missing or unreadable. None means no loader was given.
        load_imputed_sides: Loads the ids of sides impute filled from the prior
            (``is_imputed`` in the rounds' ``sides.csv``). None treats every
            side as observed.
        era_bins: Impute's era bins; None reads ``config/imputation_priors.yaml``.
    """

    design: ModelDesign
    sides: Sequence[SideInput]
    rounds: Sequence[ImputedRound]
    x_diffs: Sequence[np.ndarray]
    mp: ModelParams
    params: EvaluateParams
    measured: tuple[np.ndarray, np.ndarray]
    load_quality: Callable[[], dict[int, float]]
    published: PublishedRun
    load_neutral: Callable[[], NeutralDraws] | None = None
    load_imputed_sides: Callable[[], frozenset[int]] | None = None
    era_bins: tuple[tuple[str, int | None], ...] | None = None

    def baseline_battle_weights(self) -> dict[int, float]:
        """The baseline design's aggregation weight per ``battle_id``.

        Refit variants are weighted with these, so a variant isolates its own
        effect and does not re-measure density on its changed battle set. Density
        only: ``rule_single_scale`` is applied afterwards by ``entry_weights``, so
        it must not be baked into the map as well.
        """
        density_only = dataclasses.replace(self.mp.aggregation, rule_single_scale=1.0)
        weights = resolve_weights(self.design, density_only, None)
        return battle_weight_map(self.design, weights)

    @property
    def n_rounds(self) -> int:
        """Rounds each sensitivity fit uses."""
        return self.params.sensitivity_rounds

    @property
    def seed(self) -> int:
        """The shared seed of every sensitivity fit."""
        return self.params.seed + SENSITIVITY_SEED_OFFSET


@dataclass(frozen=True)
class VariantResult:
    """One variant's outcome.

    Attributes:
        spec: The declared variant.
        status: ``ok``, ``no_op``, ``not_converged``, ``not_evaluable`` (the
            data the variant needs is absent; not a failure) or ``error``.
        message: Why, for every status but ``ok`` and ``no_op``.
        counts: Design sizes and what the transform changed.
        seconds: Wall time.
        table: The variant ranking, only for ``ok``.
        vs_baseline: Rank comparisons against the baseline refit, by ``score``
            and by ``skill_mean``.
        vs_published: The same against the published run.
        vs_imputed_subset: ``observed_only`` only: the same comparisons against
            its companion refit on the imputed rounds, which isolates the
            effect of imputation from the change of sample.
        beta_force: The fit's pooled beta_force (see ``_beta_force_summary``),
            only for ``ok``.
    """

    spec: VariantSpec
    status: str
    message: str | None
    counts: dict[str, Any]
    seconds: float
    table: RankTable | None = None
    vs_baseline: dict[str, Any] | None = None
    vs_published: dict[str, Any] | None = None
    vs_imputed_subset: dict[str, Any] | None = None
    beta_force: dict[str, Any] | None = None

    def summary(self) -> dict[str, Any]:
        """The JSON-ready record for the report."""
        return {
            "name": self.spec.name,
            "kind": self.spec.kind,
            "description": self.spec.description,
            "options": dict(self.spec.options),
            "status": self.status,
            "message": self.message,
            "counts": self.counts,
            "seconds": self.seconds,
            "vs_baseline": self.vs_baseline,
            "vs_published": self.vs_published,
            "vs_imputed_subset": self.vs_imputed_subset,
            "beta_force": self.beta_force,
        }


@dataclass(frozen=True)
class SensitivityResult:
    """The baseline refit and its variants.

    Attributes:
        baseline: The baseline fit, None if it raised.
        baseline_error: Why the baseline is unusable, else None.
        baseline_table: The baseline ranking, None unless it converged.
        baseline_vs_published: Baseline refit against the published run.
        variants: One result per declared variant, in order.
        seconds: Wall time of the baseline refit.
        noise_floor: The baseline repeated under another seed (and, when the
            rounds on disk allow, a disjoint set of rounds), compared with the
            baseline. ``status`` is ``ok`` with ``score`` and ``skill_mean``
            comparisons, else ``not_converged`` or ``error`` with ``message``.
            None when the baseline itself is unusable.
        imputed_subset: The ``observed_only`` companion refit, None unless
            ``observed_only`` ran.
    """

    baseline: PooledResult | None
    baseline_error: str | None
    baseline_table: RankTable | None
    baseline_vs_published: dict[str, Any] | None
    variants: list[VariantResult]
    seconds: float
    noise_floor: dict[str, Any] | None = None
    imputed_subset: VariantResult | None = None

    def summary(self) -> dict[str, Any]:
        """The JSON-ready record for the report."""
        return {
            "baseline": {
                "converged": self.baseline is not None and self.baseline.converged,
                "worst": None if self.baseline is None else self.baseline.worst,
                "error": self.baseline_error,
                "seconds": self.seconds,
                "vs_published": self.baseline_vs_published,
                "beta_force": (
                    None
                    if self.baseline is None or self.baseline.pooled is None
                    else _beta_force_summary(self.baseline.pooled)
                ),
            },
            "variants": [v.summary() for v in self.variants],
            IMPUTED_SUBSET_NAME: (
                None if self.imputed_subset is None else self.imputed_subset.summary()
            ),
            "noise_floor": self.noise_floor,
        }


@dataclass(frozen=True)
class _Outcome:
    """A handler result: the design fitted and its pooled summaries."""

    design: ModelDesign
    fit: PooledFit | None
    score: np.ndarray | None
    counts: dict[str, Any]
    worst: dict[str, Any] | None


def _beta_force_summary(fit: PooledFit) -> dict[str, float | int]:
    """The pooled beta_force of one fit, with its Monte Carlo error.

    Args:
        fit: A pooled fit from ``fit_pooled``.

    Returns:
        ``mean``, ``sd``, ``fmi`` and ``between`` (the between-round variance),
        ``n_rounds``, and ``mc_se``, the Monte Carlo error of the pooled mean
        ``sqrt(between / n_rounds)``. ``mc_se`` is 0.0 for a single round, where
        the between-round variance is not defined.
    """
    n_rounds = int(fit.n_rounds)
    between = float(fit.beta_force_between)
    mc_se = sqrt(max(between, 0.0) / n_rounds) if n_rounds > 1 else 0.0
    return {
        "mean": float(fit.beta_force_mean),
        "sd": float(fit.beta_force_sd),
        "fmi": float(fit.beta_force_fmi),
        "between": between,
        "n_rounds": n_rounds,
        "mc_se": mc_se,
    }


def _comparisons(
    ref_ids: np.ndarray,
    ref_score: np.ndarray,
    ref_skill: np.ndarray,
    table: RankTable,
    top_n: int,
) -> dict[str, Any]:
    return {
        "score": rank_comparison(ref_ids, ref_score, table.ids, table.score, top_n=top_n),
        "skill_mean": rank_comparison(ref_ids, ref_skill, table.ids, table.skill_mean, top_n=top_n),
    }


def _subset_design_params(inputs: SensitivityInputs) -> DesignParams:
    """The main design's term decisions, applied to a subset of its battles.

    The defender and water/air thresholds were met on the full corpus; a subset
    that re-applied them could drop a term and then differ from the main fit by
    more than the subset itself.
    """
    return dataclasses.replace(
        inputs.mp.design,
        defender_term=inputs.design.defender_term_used,
        water_air_group=inputs.design.n_force_groups > 1,
    )


def _counts(design: ModelDesign, extra: Mapping[str, Any] | None = None) -> dict[str, Any]:
    return {"n_battles": design.n_battles, "n_generals": design.n_generals, **(extra or {})}


@dataclass(frozen=True)
class _Pending:
    """A planned refit: the design and counts to finish it with, and the job to run."""

    design: ModelDesign
    counts: dict[str, Any]
    job: FitJob


class _Deferred:
    """Marker: a post-hoc variant that needs the baseline fit, so it runs after it."""


_DEFERRED = _Deferred()


def _fitted(
    label: str,
    design: ModelDesign,
    x_diffs: Sequence[np.ndarray],
    inputs: SensitivityInputs,
    counts: Mapping[str, Any] | None = None,
    **fit_kwargs: Any,
) -> _Pending:
    """Plan a refit; the fit itself runs later, possibly in a worker process."""
    job = FitJob(
        f"sens_{label}",
        design,
        x_diffs,
        inputs.mp,
        inputs.seed,
        {"battle_weights": inputs.baseline_battle_weights(), **fit_kwargs},
        strip=inputs.params.parallel_fits > 1,
    )
    return _Pending(design, _counts(design, counts), job)


def _refit_sides(
    spec: VariantSpec,
    sides: Sequence[SideInput],
    counts: Mapping[str, Any],
    inputs: SensitivityInputs,
) -> _Outcome | _Pending | None:
    design = build_design(sides, _subset_design_params(inputs))
    if designs_equivalent(inputs.design, design):
        return None
    if design.n_battles == 0:
        raise ValueError("no battles remain after the transform")
    x_diffs = round_x_diffs(design, inputs.rounds[: inputs.n_rounds])
    return _fitted(spec.name, design, x_diffs, inputs, counts)


def _side_transform(spec: VariantSpec, inputs: SensitivityInputs) -> _Outcome | _Pending | None:
    sides, counts = apply_side_transform(spec, inputs.sides)
    return _refit_sides(spec, sides, counts, inputs)


def _design_params(spec: VariantSpec, inputs: SensitivityInputs) -> _Outcome | _Pending | None:
    """Rebuild the design from the same sides under changed DesignParams.

    The superior_* variants change how superior_partial (and, for
    superior_unclear_too, unclear rule_single) sides enter the likelihood, so
    they refit; with w = 0 the battle set and replacement population change.
    """
    params = dataclasses.replace(_subset_design_params(inputs), **dict(spec.options))
    design = build_design(inputs.sides, params)
    if designs_equivalent(inputs.design, design):
        return None
    if design.n_battles == 0:
        raise ValueError("no battles remain under these design parameters")
    x_diffs = round_x_diffs(design, inputs.rounds[: inputs.n_rounds])
    counts = {
        "sides_superior_partial": design.counts.sides_superior_partial,
        "sides_subordinate_latent": design.counts.sides_subordinate_latent,
        "generals_superior_only": design.counts.generals_superior_only,
    }
    return _fitted(spec.name, design, x_diffs, inputs, counts)


def _battle_filter(spec: VariantSpec, inputs: SensitivityInputs) -> _Outcome | _Pending | None:
    if "min_quality" in spec.options:
        sides, counts = apply_battle_filter(
            spec, inputs.sides, battle_quality=inputs.load_quality()
        )
    else:
        # Measurement-only difference: imputed x_diff is conditioned on the
        # outcome, so filtering on it would select battles by their result.
        # A battle with an unmeasured side is absent from the mapping, so kept.
        by_battle = observed_only_x_diff(inputs.design, *inputs.measured)
        sides, counts = apply_battle_filter(spec, inputs.sides, measured_x_diff=by_battle)
    return _refit_sides(spec, sides, counts, inputs)


def _design_transform(spec: VariantSpec, inputs: SensitivityInputs) -> _Outcome | _Pending | None:
    design = collapse_three_level(inputs.design)
    if designs_equivalent(inputs.design, design):
        return None
    return _fitted(spec.name, design, inputs.x_diffs[: inputs.n_rounds], inputs)


def _both_measured_subset(
    inputs: SensitivityInputs,
) -> tuple[ModelDesign, dict[int, float], dict[str, Any]]:
    """The design of battles with both sides measured, and their measured x_diff."""
    by_battle = observed_only_x_diff(inputs.design, *inputs.measured)
    sides = [s for s in inputs.sides if s.battle_id in by_battle]
    if not sides:
        raise ValueError("no battle has both sides measured")
    design = build_design(sides, _subset_design_params(inputs))
    if design.n_battles == 0:
        raise ValueError("no measured battle survives the design exclusion rules")
    return design, by_battle, {"battles_with_both_sides_measured": len(by_battle)}


def _x_source(spec: VariantSpec, inputs: SensitivityInputs) -> _Outcome | _Pending | None:
    design, by_battle, counts = _both_measured_subset(inputs)
    x = np.array([by_battle[int(b)] for b in design.battle_ids])
    return _fitted(spec.name, design, [x], inputs, counts)


def _x_source_imputed(spec: VariantSpec, inputs: SensitivityInputs) -> _Outcome | _Pending | None:
    """The observed_only battles, fitted on the imputed rounds instead."""
    design, _, counts = _both_measured_subset(inputs)
    x_diffs = round_x_diffs(design, inputs.rounds[: inputs.n_rounds])
    return _fitted(spec.name, design, x_diffs, inputs, counts)


def _priors(spec: VariantSpec, inputs: SensitivityInputs) -> _Outcome | _Pending | None:
    priors = prior_overrides(inputs.mp.priors, spec.options)
    if priors == inputs.mp.priors:
        return None
    return _fitted(
        spec.name, inputs.design, inputs.x_diffs[: inputs.n_rounds], inputs, priors=priors
    )


def _post_hoc(
    spec: VariantSpec, inputs: SensitivityInputs, baseline: PooledResult
) -> _Outcome | None:
    percentile = float(spec.options.get("replacement_percentile", inputs.mp.replacement_percentile))
    realised = spec.options.get("rank_by") == "realised"
    base_aggregation = inputs.mp.aggregation
    aggregation = AggregationConfig.from_mapping(
        {**base_aggregation.as_dict(), **aggregation_override(spec.options)}
    )
    if (
        percentile == inputs.mp.replacement_percentile
        and not realised
        and aggregation == base_aggregation
    ):
        return None
    fit = repool(
        inputs.design,
        baseline.rounds,
        replacement_percentile=percentile,
        rank_by=inputs.mp.rank_by,
        war_aggregation=aggregation,
    )
    score = fit.realised_mean if realised else fit.score
    return _Outcome(inputs.design, fit, score, _counts(inputs.design), None)


def _regime_shift(spec: VariantSpec, inputs: SensitivityInputs) -> _Outcome | _Pending | None:
    """Refit with every side's log troops moved along reconcile's ``g_unlabelled``.

    Reconcile's shared unlabelled-regime offset ``g_unlabelled`` is its largest
    shared error. Side s moves by ``B_s * n_sd * sd(g_unlabelled)`` in every
    imputed round, ``B_s`` being the least-squares slope of the side's neutral
    draws on ``g_unlabelled`` (``a_era`` as a second regressor when present).
    A side with no usable slope of its own (absent from the draws file, or
    filled from the prior by impute) takes the precision-weighted mean slope of
    the observed sides in its era. The per-battle force ratio is then rebuilt
    from the shifted rounds.

    Each round already carries a draw of reconcile's shared parameters, so the
    rounds are a dispersed set; the shift moves the centre of that set by
    +/- n_sd of ``g_unlabelled``. The variant tests misspecification of g's
    posterior mean (the faithful-component prior choice), not the spread. It is
    also an approximation: an imputed side's value depends on the observed
    sides through the imputation model, which is not re-run.

    Raises:
        NotEvaluableError: If there is no loader, or the draws lack
            ``g_unlabelled`` or it has no spread.
    """
    if inputs.load_neutral is None:
        raise NotEvaluableError("no neutral draws loader was supplied")
    neutral = inputs.load_neutral()
    sd = g_unlabelled_sd(neutral)
    own_slopes = g_unlabelled_slopes(neutral)
    imputed = inputs.load_imputed_sides() if inputs.load_imputed_sides else frozenset()
    era_bins = inputs.era_bins if inputs.era_bins is not None else _impute_era_bins()
    slopes, filled = fill_weak_slopes(own_slopes, neutral, inputs.sides, imputed, era_bins)
    shift = float(spec.options["n_sd"]) * sd
    used = inputs.rounds[: inputs.n_rounds]
    x_diffs = round_x_diffs(inputs.design, shift_rounds(used, slopes, shift))
    counts = {
        "g_unlabelled_sd": sd,
        "shift": shift,
        "sides_imputed_flagged": len(imputed),
        **{f"sides_{k}": v for k, v in filled.items()},
    }
    if all(
        np.allclose(new, old)
        for new, old in zip(x_diffs, round_x_diffs(inputs.design, used), strict=True)
    ):
        return None
    return _fitted(spec.name, inputs.design, x_diffs, inputs, counts)


def _impute_era_bins() -> tuple[tuple[str, int | None], ...]:
    """Impute's era bins from its priors file, or why they cannot be read."""
    try:
        return load_priors().era_bins
    except (OSError, ValueError, KeyError) as exc:
        raise NotEvaluableError(
            f"cannot read impute's era bins: {type(exc).__name__}: {exc}"
        ) from exc


def _dispatch(
    spec: VariantSpec, inputs: SensitivityInputs, baseline: PooledResult | None
) -> _Outcome | _Pending | _Deferred | None:
    if spec.kind == "side_transform":
        return _side_transform(spec, inputs)
    if spec.kind == "battle_filter":
        return _battle_filter(spec, inputs)
    if spec.kind == "design_transform":
        return _design_transform(spec, inputs)
    if spec.kind == "design_params":
        return _design_params(spec, inputs)
    if spec.kind == "x_source":
        if spec.name == IMPUTED_SUBSET_NAME:
            return _x_source_imputed(spec, inputs)
        return _x_source(spec, inputs)
    if spec.kind == "priors":
        return _priors(spec, inputs)
    if spec.kind == "regime_shift":
        return _regime_shift(spec, inputs)
    if baseline is None:
        return _DEFERRED
    return _post_hoc(spec, inputs, baseline)


def _finish(
    spec: VariantSpec,
    outcome: _Outcome,
    inputs: SensitivityInputs,
    base: RankTable,
    seconds: float,
) -> VariantResult:
    if outcome.fit is None or outcome.score is None:
        return VariantResult(
            spec,
            STATUS_NOT_CONVERGED,
            f"refit did not converge: {outcome.worst}",
            outcome.counts,
            seconds,
        )
    table = RankTable.of(outcome.design.general_ids, outcome.score, outcome.fit.skill_mean)
    top_n = inputs.params.top_n
    pub = inputs.published
    beta_force = _beta_force_summary(outcome.fit)
    logger.info("evaluate_variant_beta_force", variant=spec.name, **beta_force)
    return VariantResult(
        spec,
        STATUS_OK,
        None,
        outcome.counts,
        seconds,
        table,
        _comparisons(base.ids, base.score, base.skill_mean, table, top_n),
        _comparisons(pub.general_ids, pub.score, pub.skill_mean, table, top_n),
        beta_force=beta_force,
    )


@dataclass(frozen=True)
class _Plan:
    """A variant after planning, before its fit: a final result, a job, or post-hoc.

    Attributes:
        spec: The declared variant.
        seconds: Time spent planning (design rebuilds, lazy loads).
        final: The finished result for a variant that needs no fit (``no_op``,
            ``not_evaluable``, ``error``).
        pending: The refit to run.
        deferred: A post-hoc variant that runs on the baseline's kept draws.
    """

    spec: VariantSpec
    seconds: float
    final: VariantResult | None = None
    pending: _Pending | None = None
    deferred: bool = False


def _plan_variant(spec: VariantSpec, inputs: SensitivityInputs) -> _Plan:
    """Rebuild what the variant refits, in the parent (the loaders may read the database)."""
    start = time.perf_counter()
    try:
        outcome = _dispatch(spec, inputs, None)
        seconds = time.perf_counter() - start
        if outcome is None:
            return _Plan(spec, seconds, final=VariantResult(spec, STATUS_NO_OP, None, {}, seconds))
        if isinstance(outcome, _Pending):
            return _Plan(spec, seconds, pending=outcome)
        return _Plan(spec, seconds, deferred=isinstance(outcome, _Deferred))
    except NotEvaluableError as exc:
        logger.warning("evaluate_variant_not_evaluable", variant=spec.name, reason=str(exc))
        seconds = time.perf_counter() - start
        return _Plan(
            spec, seconds, final=VariantResult(spec, STATUS_NOT_EVALUABLE, str(exc), {}, seconds)
        )
    except Exception as exc:
        # One variant raising must not take the other variants with it.
        message = f"{type(exc).__name__}: {exc}"
        logger.error("evaluate_variant_failed", variant=spec.name, error=message)
        seconds = time.perf_counter() - start
        return _Plan(spec, seconds, final=VariantResult(spec, STATUS_ERROR, message, {}, seconds))


def _complete_variant(
    plan: _Plan,
    fitted: FitJobResult | None,
    inputs: SensitivityInputs,
    baseline: PooledResult,
    base: RankTable,
) -> VariantResult:
    """Turn a plan and its fit result into the variant's result."""
    if plan.final is not None:
        return plan.final
    spec = plan.spec
    start = time.perf_counter()
    try:
        if plan.deferred:
            outcome = _post_hoc(spec, inputs, baseline)
            seconds = plan.seconds + time.perf_counter() - start
            if outcome is None:
                return VariantResult(spec, STATUS_NO_OP, None, {}, seconds)
            return _finish(spec, outcome, inputs, base, seconds)
        assert plan.pending is not None and fitted is not None
        seconds = plan.seconds + fitted.seconds
        if fitted.result is None:
            logger.error("evaluate_variant_failed", variant=spec.name, error=fitted.error)
            return VariantResult(spec, STATUS_ERROR, fitted.error, {}, seconds)
        fit = fitted.result.pooled
        outcome = _Outcome(
            plan.pending.design,
            fit,
            None if fit is None else fit.score,
            plan.pending.counts,
            fitted.result.worst,
        )
        return _finish(spec, outcome, inputs, base, seconds)
    except Exception as exc:
        message = f"{type(exc).__name__}: {exc}"
        logger.error("evaluate_variant_failed", variant=spec.name, error=message)
        return VariantResult(spec, STATUS_ERROR, message, {}, plan.seconds)


def _baseline_job(inputs: SensitivityInputs) -> FitJob:
    return FitJob(
        "sens_baseline",
        inputs.design,
        inputs.x_diffs[: inputs.n_rounds],
        inputs.mp,
        inputs.seed,
        {},
        strip=inputs.params.parallel_fits > 1,
    )


def _baseline_outcome(done: FitJobResult) -> tuple[PooledResult | None, str | None]:
    """The baseline result and, if it is unusable, why."""
    if done.result is None:
        logger.error("evaluate_baseline_failed", error=done.error)
        return None, done.error
    if not done.result.converged:
        return done.result, f"baseline refit did not converge: {done.result.worst}"
    return done.result, None


def _noise_floor_job(inputs: SensitivityInputs) -> tuple[FitJob, dict[str, Any]]:
    """The baseline under another seed, on disjoint rounds if enough exist.

    Variant-versus-baseline gaps are only meaningful against this: it is how
    far two fits of the same model differ by Monte Carlo and round choice alone.
    """
    n = inputs.n_rounds
    disjoint = len(inputs.x_diffs) >= 2 * n
    x_diffs = inputs.x_diffs[n : 2 * n] if disjoint else inputs.x_diffs[:n]
    rounds_used = list(range(n, 2 * n)) if disjoint else list(range(n))
    meta = {"rounds_used": rounds_used, "disjoint_rounds": disjoint}
    job = FitJob(
        "sens_noise_floor",
        inputs.design,
        x_diffs,
        inputs.mp,
        inputs.seed + NOISE_FLOOR_SEED_OFFSET,
        {},
        strip=inputs.params.parallel_fits > 1,
    )
    return job, meta


def _noise_floor(
    done: FitJobResult, meta: dict[str, Any], inputs: SensitivityInputs, base: RankTable
) -> dict[str, Any]:
    """Compare the noise-floor refit with the baseline."""
    if done.result is None:
        logger.error("evaluate_noise_floor_failed", error=done.error)
        return {"status": STATUS_ERROR, "message": done.error, **meta}
    result = done.result
    fit = result.pooled
    if not result.converged or fit is None:
        return {
            "status": STATUS_NOT_CONVERGED,
            "message": f"noise-floor refit did not converge: {result.worst}",
            **meta,
        }
    table = RankTable.of(inputs.design.general_ids, fit.score, fit.skill_mean)
    comparisons = _comparisons(base.ids, base.score, base.skill_mean, table, inputs.params.top_n)
    beta_force = _beta_force_summary(fit)
    logger.info("evaluate_variant_beta_force", variant="noise_floor", **beta_force)
    return {
        "status": STATUS_OK,
        "message": None,
        **meta,
        **comparisons,
        "beta_force": beta_force,
    }


def _companion_spec(observed: VariantSpec) -> VariantSpec:
    return dataclasses.replace(
        observed,
        name=IMPUTED_SUBSET_NAME,
        description="The observed_only battles fitted on the imputed rounds' x_diff",
    )


def _attach_companion(
    results: list[VariantResult], companion: VariantResult | None, top_n: int
) -> tuple[list[VariantResult], VariantResult | None]:
    """Compare observed_only against its companion refit, when observed_only is ok."""
    index = next(
        (
            i
            for i, r in enumerate(results)
            if r.spec.name == OBSERVED_ONLY_NAME and r.status == STATUS_OK
        ),
        None,
    )
    if index is None or companion is None:
        return results, None
    observed = results[index]
    if companion.table is None or observed.table is None:
        return results, companion
    versus = _comparisons(
        companion.table.ids,
        companion.table.score,
        companion.table.skill_mean,
        observed.table,
        top_n,
    )
    updated = list(results)
    updated[index] = dataclasses.replace(observed, vs_imputed_subset=versus)
    return updated, companion


def run_sensitivity(
    inputs: SensitivityInputs, variants: Sequence[VariantSpec]
) -> SensitivityResult:
    """Refit the baseline, a noise-floor repeat and every variant, then compare rankings.

    The refits are independent, so they run in ``params.parallel_fits`` worker
    processes. Everything that reads the database (variant planning, the lazy
    loaders) happens here in the parent before dispatch, and results are
    consumed in the sequential order: baseline, variants, the ``observed_only``
    companion, noise floor.

    Args:
        inputs: The shared inputs.
        variants: Parsed variants.

    Returns:
        The baseline and one result per variant. A variant that raises is
        reported as ``error``; a baseline that fails to converge makes every
        variant ``not_converged`` (the variant fits already started are
        discarded). When ``observed_only`` is ok, its companion
        ``observed_only_imputed_subset`` is refitted and ``observed_only`` is
        also compared against it; the companion is fitted alongside the others
        and discarded if ``observed_only`` is not ok.
    """
    plans = [_plan_variant(v, inputs) for v in variants]
    observed_plan = next((p for p in plans if p.spec.name == OBSERVED_ONLY_NAME), None)
    companion_plan = (
        None
        if observed_plan is None or observed_plan.pending is None
        else _plan_variant(_companion_spec(observed_plan.spec), inputs)
    )
    noise_job, noise_meta = _noise_floor_job(inputs)
    jobs = [_baseline_job(inputs)]
    jobs += [p.pending.job for p in plans if p.pending is not None]
    if companion_plan is not None and companion_plan.pending is not None:
        jobs.append(companion_plan.pending.job)
    jobs.append(noise_job)

    stream = map_ordered(
        run_fit_job,
        jobs,
        max_workers=inputs.params.parallel_fits,
        describe=lambda job: job.label,
    )
    try:
        baseline_done = next(stream)
        baseline, error = _baseline_outcome(baseline_done)
        seconds = baseline_done.seconds
        fit = None if baseline is None else baseline.pooled
        if baseline is None or fit is None:
            skipped = [VariantResult(v, STATUS_NOT_CONVERGED, error, {}, 0.0) for v in variants]
            return SensitivityResult(baseline, error, None, None, skipped, seconds)
        base = RankTable.of(inputs.design.general_ids, fit.score, fit.skill_mean)
        logger.info("evaluate_variant_beta_force", variant="baseline", **_beta_force_summary(fit))
        pub = inputs.published
        vs_pub = _comparisons(pub.general_ids, pub.score, pub.skill_mean, base, inputs.params.top_n)
        results = [
            _complete_variant(
                p, next(stream) if p.pending is not None else None, inputs, baseline, base
            )
            for p in plans
        ]
        companion: VariantResult | None = None
        if companion_plan is not None:
            fitted = next(stream) if companion_plan.pending is not None else None
            companion = _complete_variant(companion_plan, fitted, inputs, baseline, base)
        results, companion = _attach_companion(results, companion, inputs.params.top_n)
        floor = _noise_floor(next(stream), noise_meta, inputs, base)
    finally:
        stream.close()
    return SensitivityResult(baseline, None, base, vs_pub, results, seconds, floor, companion)
