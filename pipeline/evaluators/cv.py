"""Held-out cross-validation: fold fits, prediction and scoring."""

from __future__ import annotations

import time
from collections.abc import Sequence
from dataclasses import dataclass
from typing import Any

import numpy as np
import structlog

from pipeline.evaluators.config import EvaluateParams
from pipeline.evaluators.fit import PooledResult, fit_joint, fit_pooled
from pipeline.evaluators.folds import assign_folds, train_weight
from pipeline.evaluators.predict import (
    binary_metrics,
    force_only_baseline,
    heldout_x_diff_draws,
    log_score,
    predict_category_probs,
    prior_x_diff_draws,
    ranked_probability_score,
)
from pipeline.evaluators.reimpute import FoldReimputerFn
from pipeline.modelers.config import ModelParams
from pipeline.modelers.load import ImputedRound
from pipeline.modelers.ordinal import N_LEVELS
from pipeline.modelers.records import ModelDesign
from pipeline.parallel import map_ordered

__all__ = [
    "CVArm",
    "CVResult",
    "FoldRecord",
    "check_cv_leak",
    "run_cross_validation",
    "score_predictions",
]

logger = structlog.get_logger()

# Fold fits use seeds seed + FOLD_SEED_STRIDE * (fold + 1) + round, so folds
# never share a round seed with each other or with the sensitivity fits.
FOLD_SEED_STRIDE = 1000
# Offset of the held-out x_diff generator from the base seed.
PREDICTION_SEED_OFFSET = 7_000
# Joint-arm fold fits use seed + JOINT_SEED_OFFSET + fold: far from the imputed
# arm's seeds and from the 100_000 retry offset, so no two fits share a stream.
JOINT_SEED_OFFSET = 2_000_000


@dataclass(frozen=True)
class FoldRecord:
    """One fold's fit status.

    Attributes:
        fold: Fold index.
        n_held_out: Battles held out.
        converged: Whether every round met the write thresholds.
        worst: Worst-case convergence numbers, None if the fit raised.
        error: Exception text if the fit raised, else None.
        seconds: Wall time of the fit and prediction.
        reimpute: Per-fold re-imputation statistics (``theta_beta_force_mean``,
            ``cap_hit_rate``, ``theta_fit_seconds``), or None when the fold
            trained on the shared rounds.
    """

    fold: int
    n_held_out: int
    converged: bool
    worst: dict[str, Any] | None
    error: str | None
    seconds: float
    reimpute: dict[str, Any] | None = None


@dataclass(frozen=True)
class CVArm:
    """One cross-validation arm: fold records, predictions and scores.

    Attributes:
        folds: One record per fold.
        probs: ``(n_battles, 5)`` predicted level probabilities; NaN rows for
            battles of unconverged folds.
        predicted: Whether a battle has predictions.
        metrics: Scores over the predicted battles, including
            ``on_force_baseline_mask``: the model's binary scores on exactly the
            battles the ``force_only`` baseline covers.
        baselines: ``chance`` and ``force_only`` scores on the same battles.
        heldout_prior: Which outcome-free prior drew the held-out ``x_diff``:
            ``plain`` (:func:`pipeline.modelers.model.joint_x_diff_prior`),
            ``impute`` (the impute run's persisted covariate-only moments) or
            ``joint_latent`` for the joint arm, which draws its own.
    """

    folds: list[FoldRecord]
    probs: np.ndarray
    predicted: np.ndarray
    metrics: dict[str, Any]
    baselines: dict[str, Any]
    heldout_prior: str = "plain"


@dataclass(frozen=True)
class CVResult:
    """Cross-validation output.

    The top-level ``folds``, ``probs``, ``predicted``, ``metrics`` and
    ``baselines`` are the imputed arm (trained on imputed ``x_diff``,
    predicting from the measurement-only prior): the one the gates use and the
    one the published ranking resembles. ``joint`` is the joint latent-troops
    arm.

    Attributes:
        folds: Imputed-arm fold records.
        fold_of: Fold id per battle.
        probs: Imputed-arm probabilities, shape ``(n_battles, 5)``.
        predicted: Imputed-arm prediction mask.
        metrics: Imputed-arm scores.
        baselines: Imputed-arm ``chance`` and ``force_only`` scores.
        joint: The joint-latent arm.
        impute_prior: Under per-fold re-imputation, the imputed arm's fits
            predicted from the impute run's own outcome-free moments
            (``heldout_prior: impute``); None otherwise. The gates never read it.
        common: Both arms scored on the battles both predicted, so a failed
            fold in one arm does not make the arms incomparable: ``n_common``
            and per arm ``n_scored``, ``metrics`` and ``baselines``.
        leak_affected: True when the training rounds were conditioned on the
            outcome model (substantive) and no per-fold theta was available,
            so the imputed arm's scores are optimistic. False when each fold
            re-imputed its own rounds.
    """

    folds: list[FoldRecord]
    fold_of: np.ndarray
    probs: np.ndarray
    predicted: np.ndarray
    metrics: dict[str, Any]
    baselines: dict[str, Any]
    joint: CVArm
    leak_affected: bool = False
    impute_prior: CVArm | None = None
    common: dict[str, Any] | None = None


def _predict_from_prior(
    design: ModelDesign,
    result: PooledResult,
    held_out: np.ndarray,
    mu: np.ndarray,
    sd: np.ndarray,
    rng: np.random.Generator,
) -> np.ndarray:
    """Round-averaged probabilities with held-out ``x_diff ~ N(mu, sd)`` (outcome-free)."""
    per_round: list[np.ndarray] = []
    for rnd in result.rounds:
        if rnd.draws is None:
            raise ValueError("converged fold has a round without draws")
        x = prior_x_diff_draws(mu, sd, rnd.draws.n_draws, rng)
        per_round.append(predict_category_probs(design, rnd.draws, x, held_out))
    return np.asarray(np.mean(per_round, axis=0))


def _predict_fold(
    design: ModelDesign,
    result: PooledResult,
    held_out: np.ndarray,
    obs_mean: np.ndarray,
    obs_sd: np.ndarray,
    sigma_w: float,
    rng: np.random.Generator,
) -> np.ndarray:
    """Round-averaged probabilities for the held-out battles.

    The held-out battles' imputed ``x_diff`` is never read: impute conditions
    on the outcome, so it would leak the result.
    """
    per_round: list[np.ndarray] = []
    for rnd in result.rounds:
        if rnd.draws is None:
            raise ValueError("converged fold has a round without draws")
        x = heldout_x_diff_draws(design, obs_mean, obs_sd, sigma_w, rnd.draws.n_draws, rng)
        per_round.append(predict_category_probs(design, rnd.draws, x, held_out))
    return np.asarray(np.mean(per_round, axis=0))


def _run_fold(
    design: ModelDesign,
    x_diffs: Sequence[np.ndarray],
    folds: np.ndarray,
    fold: int,
    mp: ModelParams,
    seed: int,
    measured: tuple[np.ndarray, np.ndarray],
    reimputer: FoldReimputerFn | None = None,
    x_prior: tuple[np.ndarray, np.ndarray] | None = None,
) -> tuple[FoldRecord, np.ndarray | None, np.ndarray | None]:
    """One fold: probabilities from the plain prior, and from ``x_prior`` when given."""
    held_out = np.flatnonzero(folds == fold)
    start = time.perf_counter()
    probs: np.ndarray | None = None
    probs_impute: np.ndarray | None = None
    worst: dict[str, Any] | None = None
    error: str | None = None
    converged = False
    reimpute_stats: dict[str, Any] | None = None
    try:
        fold_x = x_diffs
        if reimputer is not None:
            # A theta_f that does not converge raises: the fold fails loudly
            # rather than falling back to the leaking shared rounds.
            fold_rounds = reimputer(folds, fold)
            fold_x = fold_rounds.x_diffs
            reimpute_stats = fold_rounds.stats
        result = fit_pooled(
            design,
            fold_x,
            mp,
            seed=seed + FOLD_SEED_STRIDE * (fold + 1),
            label=f"cv_fold_{fold}",
            loglik_weight=train_weight(folds, fold),
            reduce=False,  # prediction reads only each round's draws
        )
        worst, converged = result.worst, result.converged
        if converged:
            rng = np.random.default_rng(seed + PREDICTION_SEED_OFFSET + fold)
            probs = _predict_fold(design, result, held_out, *measured, mp.joint_sigma_w, rng)
            if x_prior is not None:
                # Same seed as the plain path, so the two differ only through the prior.
                rng_impute = np.random.default_rng(seed + PREDICTION_SEED_OFFSET + fold)
                probs_impute = _predict_from_prior(design, result, held_out, *x_prior, rng_impute)
    except Exception as exc:
        # One fold's failure must not discard the other folds' predictions.
        error = f"{type(exc).__name__}: {exc}"
        logger.error("evaluate_cv_fold_failed", fold=fold, error=error)
    record = FoldRecord(
        fold,
        int(held_out.size),
        converged,
        worst,
        error,
        time.perf_counter() - start,
        reimpute_stats,
    )
    return record, probs, probs_impute


def _run_joint_fold(
    design: ModelDesign,
    folds: np.ndarray,
    fold: int,
    mp: ModelParams,
    seed: int,
    measured: tuple[np.ndarray, np.ndarray],
) -> tuple[FoldRecord, np.ndarray | None]:
    """One joint-latent fold fit, predicting from its own ``x_diff_latent`` draws.

    With weight 0 a held-out battle's outcome never touches its latent
    difference, so its draws are the measurement prior propagated through the
    fit.
    """
    held_out = np.flatnonzero(folds == fold)
    start = time.perf_counter()
    probs: np.ndarray | None = None
    worst: dict[str, Any] | None = None
    error: str | None = None
    converged = False
    try:
        result = fit_joint(
            design,
            *measured,
            mp,
            seed=seed + JOINT_SEED_OFFSET + fold,
            label=f"cv_joint_fold_{fold}",
            loglik_weight=train_weight(folds, fold),
        )
        worst, converged = result.worst, result.converged
        if converged:
            if result.draws is None or result.draws.x_diff is None:
                raise ValueError("converged joint fit has no x_diff_latent draws")
            probs = predict_category_probs(design, result.draws, result.draws.x_diff, held_out)
    except Exception as exc:
        # The joint arm is diagnostic: its failure is recorded, never fatal.
        error = f"{type(exc).__name__}: {exc}"
        logger.error("evaluate_cv_joint_fold_failed", fold=fold, error=error)
    record = FoldRecord(
        fold, int(held_out.size), converged, worst, error, time.perf_counter() - start
    )
    return record, probs


@dataclass(frozen=True)
class _FoldTask:
    """One fold fit (``arm`` ``imputed`` or ``joint``) as plain, picklable data."""

    arm: str
    fold: int
    design: ModelDesign
    train_x: Sequence[np.ndarray]
    folds: np.ndarray
    mp: ModelParams
    seed: int
    measured: tuple[np.ndarray, np.ndarray]
    reimputer: FoldReimputerFn | None
    x_prior: tuple[np.ndarray, np.ndarray] | None


def _fold_task(
    arm: str,
    fold: int,
    design: ModelDesign,
    train_x: Sequence[np.ndarray],
    folds: np.ndarray,
    mp: ModelParams,
    seed: int,
    measured: tuple[np.ndarray, np.ndarray],
    reimputer: FoldReimputerFn | None,
    x_prior: tuple[np.ndarray, np.ndarray] | None,
) -> _FoldTask:
    """Build a task; the joint arm ignores the rounds and reimputer, so they are not shipped."""
    if arm == "joint":
        return _FoldTask(arm, fold, design, [], folds, mp, seed, measured, None, None)
    return _FoldTask(arm, fold, design, train_x, folds, mp, seed, measured, reimputer, x_prior)


def _describe_fold_task(task: _FoldTask) -> str:
    return f"cv {task.arm} fold {task.fold}"


def _run_fold_task(
    task: _FoldTask,
) -> tuple[FoldRecord, np.ndarray | None, np.ndarray | None]:
    """Worker entry point. Both fold functions catch their own failures, so a
    fold that raises comes back as a record with ``error`` set, never as an exception.
    """
    if task.arm == "joint":
        record, probs = _run_joint_fold(
            task.design, task.folds, task.fold, task.mp, task.seed, task.measured
        )
        return record, probs, None
    return _run_fold(
        task.design,
        task.train_x,
        task.folds,
        task.fold,
        task.mp,
        task.seed,
        task.measured,
        task.reimputer,
        task.x_prior,
    )


def score_predictions(
    design: ModelDesign,
    probs: np.ndarray,
    predicted: np.ndarray,
    x_measured: np.ndarray,
    n_bins: int,
) -> tuple[dict[str, Any], dict[str, Any]]:
    """Score predictions and the chance and force-only baselines.

    Args:
        design: The design.
        probs: ``(n_battles, 5)`` probabilities, rows used where ``predicted``.
        predicted: Boolean mask of predicted battles.
        x_measured: Measured ``x_A - x_B`` per battle, NaN if unmeasured.
        n_bins: Calibration bins.

    Returns:
        ``(metrics, baselines)``; baselines cover the same battles.
        ``metrics["on_force_baseline_mask"]`` scores the model on the battles
        with both sides measured, the set ``force_only`` covers.
    """
    k_lo, k_hi = design.k_lo[predicted], design.k_hi[predicted]
    sub = probs[predicted]
    exact = k_lo == k_hi
    uniform = np.full_like(sub, 1.0 / N_LEVELS)
    metrics = {
        "n_battles": design.n_battles,
        "n_predicted": int(predicted.sum()),
        "n_exact": int(exact.sum()),
        "binary": binary_metrics(sub, k_lo, k_hi, n_bins),
        "ranked_probability_score": ranked_probability_score(sub[exact], k_lo[exact]),
        "log_score": log_score(sub, k_lo, k_hi),
    }
    chance_binary = binary_metrics(uniform, k_lo, k_hi, n_bins)
    chance = {
        "accuracy": 0.5,
        "brier": 0.25,
        "n": chance_binary["n"],
        "ranked_probability_score": ranked_probability_score(uniform[exact], k_lo[exact]),
        "log_score": log_score(uniform, k_lo, k_hi),
    }
    masked = np.where(predicted, x_measured, np.nan)
    # Like for like with force_only: the same battles, scored for the model.
    on_mask = np.isfinite(masked)
    metrics["on_force_baseline_mask"] = binary_metrics(
        probs[on_mask], design.k_lo[on_mask], design.k_hi[on_mask], n_bins
    )
    baselines = {
        "chance": chance,
        "force_only": force_only_baseline(masked, design.k_lo, design.k_hi),
    }
    return metrics, baselines


def _per_fold_scores(
    design: ModelDesign,
    probs: np.ndarray,
    predicted: np.ndarray,
    folds: np.ndarray,
    n_bins: int,
) -> list[dict[str, Any]]:
    """Accuracy and Brier per held-out fold, so a weak fold is visible.

    A fold with no predictions (a failed fit) or no decided battles gets None,
    not NaN, so the metrics serialise to strict JSON.
    """
    out: list[dict[str, Any]] = []
    n_folds = int(folds.max()) + 1 if folds.size else 0
    for fold in range(n_folds):
        m = predicted & (folds == fold)
        n_predicted = int(m.sum())
        accuracy: float | None = None
        brier: float | None = None
        if n_predicted:
            binary = binary_metrics(probs[m], design.k_lo[m], design.k_hi[m], n_bins)
            if binary["n"]:
                accuracy = binary["accuracy"]
                brier = binary["brier"]
        out.append({"fold": fold, "n_predicted": n_predicted, "accuracy": accuracy, "brier": brier})
    return out


def _score_arm(
    design: ModelDesign,
    records: list[FoldRecord],
    probs: np.ndarray,
    x_measured: np.ndarray,
    n_bins: int,
    folds: np.ndarray,
    heldout_prior: str = "plain",
) -> CVArm:
    predicted = np.isfinite(probs).all(axis=1)
    metrics, baselines = score_predictions(design, probs, predicted, x_measured, n_bins)
    metrics["per_fold"] = _per_fold_scores(design, probs, predicted, folds, n_bins)
    return CVArm(records, probs, predicted, metrics, baselines, heldout_prior)


def _common_scores(
    design: ModelDesign,
    imputed: CVArm,
    joint: CVArm,
    x_measured: np.ndarray,
    n_bins: int,
) -> dict[str, Any]:
    """Score both arms on the battles both predicted.

    A failed fold removes its battles from one arm only, which would make the
    arms' headline scores cover different battles. ``n_scored`` is each arm's
    own count, ``n_common`` the intersection scored here.
    """
    common = imputed.predicted & joint.predicted
    out: dict[str, Any] = {"n_common": int(common.sum())}
    for name, arm in (("imputed", imputed), ("joint", joint)):
        section: dict[str, Any] = {"n_scored": int(arm.predicted.sum())}
        if common.any():
            metrics, baselines = score_predictions(design, arm.probs, common, x_measured, n_bins)
            section.update(metrics=metrics, baselines=baselines)
        out[name] = section
    return out


def check_cv_leak(rounds: Sequence[ImputedRound], *, allow: bool, reimputing: bool = False) -> bool:
    """Refuse, or flag, cross-validation on outcome-conditioned rounds.

    Substantive rounds were accepted against an outcome-model fit made on every
    battle, held-out ones included, so a fold's training x_diff carries the
    held-out outcomes. Unless each fold fits its own theta and redraws its
    rounds (``reimputing``) the imputed arm's scores are optimistic.

    Args:
        rounds: The rounds the training x_diffs come from.
        allow: ``allow_cv_leak_substantive``.
        reimputing: Each fold re-imputes its own training rounds, so nothing leaks.

    Returns:
        True if the rounds are substantive, the folds share them and the leak
        was allowed.

    Raises:
        ValueError: If the rounds are substantive and ``allow`` is False.
    """
    if reimputing or not any(r.outcome_conditioning == "substantive" for r in rounds):
        return False
    if not allow:
        raise ValueError(
            "cross-validation would score outcome-conditioned (substantive) imputed rounds: "
            "their x_diff carries the held-out battles' outcomes through the outcome-model "
            "fit, so held-out scores leak. Evaluate covariate-mode rounds, or set "
            "allow_cv_leak_substantive: true to run anyway (the result is marked leak_affected)."
        )
    logger.warning(
        "evaluate_cv_leak_substantive",
        hint="held-out scores on substantive rounds are optimistic; marked leak_affected",
    )
    return True


def run_cross_validation(
    design: ModelDesign,
    x_diffs: Sequence[np.ndarray],
    mp: ModelParams,
    params: EvaluateParams,
    measured: tuple[np.ndarray, np.ndarray],
    *,
    leak_affected: bool = False,
    reimputer: FoldReimputerFn | None = None,
) -> CVResult:
    """Cross-validate the model by battle, in two arms.

    The imputed arm trains on imputed ``x_diff`` rounds and predicts from the
    measurement-only prior. Imputation conditions on the outcome, so that arm
    mixes model quality with a circularity penalty (train and test ``x_diff``
    come from different generators). The joint arm trains and predicts inside
    one joint latent-troops model, so both come from the same generator; the
    two together separate the penalty from the model.

    Args:
        design: The design.
        x_diffs: Imputed ``x_A - x_B`` rounds; the first ``cv_rounds`` train.
        mp: Model parameters for the fits.
        params: Evaluate parameters.
        measured: ``(obs_mean, obs_sd)`` per side index.
        leak_affected: From :func:`check_cv_leak`; recorded on the result.
        reimputer: Redraws each fold's training rounds (substantive rounds);
            None trains every fold on ``x_diffs``.

    Returns:
        Both arms. A fold that did not converge has no predictions and its
        battles are left out of that arm's scores. The joint arm not
        converging is recorded and does not fail the stage.
    """
    folds = assign_folds(design.n_battles, params.held_out_folds, params.seed)
    shape = (design.n_battles, N_LEVELS)
    probs = np.full(shape, np.nan)
    impute_probs = np.full(shape, np.nan)
    x_prior = None if reimputer is None else getattr(reimputer, "x_prior", None)
    joint_probs = np.full(shape, np.nan)
    records: list[FoldRecord] = []
    joint_records: list[FoldRecord] = []
    train_x = list(x_diffs)[: params.cv_rounds]
    # Fold fits are independent and each sets its own seeds, so they run in
    # workers; results come back in this order and are filled in here.
    tasks = [
        _fold_task(arm, fold, design, train_x, folds, mp, params.seed, measured, reimputer, x_prior)
        for fold in range(params.held_out_folds)
        for arm in ("imputed", "joint")
    ]
    for task, (record, fold_probs, fold_impute) in zip(
        tasks,
        map_ordered(
            _run_fold_task,
            tasks,
            max_workers=params.parallel_fits,
            describe=_describe_fold_task,
        ),
        strict=True,
    ):
        held = folds == task.fold
        if task.arm == "joint":
            joint_records.append(record)
            if fold_probs is not None:
                joint_probs[held] = fold_probs
            continue
        records.append(record)
        if fold_probs is not None:
            probs[held] = fold_probs
        if fold_impute is not None:
            impute_probs[held] = fold_impute
    obs_mean = measured[0]
    x_measured = obs_mean[design.side_a] - obs_mean[design.side_b]
    bins = params.calibration_bins
    imputed = _score_arm(design, records, probs, x_measured, bins, folds)
    joint = _score_arm(design, joint_records, joint_probs, x_measured, bins, folds, "joint_latent")
    impute_prior = (
        None
        if x_prior is None
        else _score_arm(design, records, impute_probs, x_measured, bins, folds, "impute")
    )
    return CVResult(
        imputed.folds,
        folds,
        imputed.probs,
        imputed.predicted,
        imputed.metrics,
        imputed.baselines,
        joint,
        leak_affected,
        impute_prior,
        _common_scores(design, imputed, joint, x_measured, bins),
    )
