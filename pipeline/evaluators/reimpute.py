"""Per-fold re-imputation for cross-validation on substantive rounds (H2, handover-log 44 18.11).

Substantive rounds were accepted against an outcome-model fit made on every
battle, and drawn with every battle's outcome, so a fold's training ``x_diff``
carries the held-out outcomes. Each fold therefore:

1. fits its own outcome model ``theta_f`` on the impute-derived x prior
   (:func:`pipeline.modelers.model.build_measurement_model`) with likelihood
   weight 0 on the held-out battles (those enter the graph through their x
   prior alone, which is outcome-free);
2. redraws its rounds from the persisted covariate-model posterior, accepting
   against ``theta_f`` on training battles only; held-out battles keep the
   plain covariate draw.

Held-out ``x`` for prediction stays outcome-blind
(:func:`pipeline.evaluators.predict.heldout_x_diff_draws`).
"""

from __future__ import annotations

import time
from collections.abc import Callable, Sequence
from dataclasses import dataclass, replace
from pathlib import Path
from typing import Any, Final, Protocol

import numpy as np
import structlog

from pipeline.evaluators.folds import train_weight
from pipeline.evaluators.target import round_x_diffs
from pipeline.imputers.conditional import draw_rounds
from pipeline.imputers.refit_inputs import RefitInputs, load_refit_inputs
from pipeline.imputers.smc import OutcomeDraws, build_smc_plan
from pipeline.imputers.smc_theta import THETA_FIT_SEED_OFFSET
from pipeline.modelers.config import ModelParams, model_priors_digest
from pipeline.modelers.design import structural_hash
from pipeline.modelers.fitting import fit_with_retry
from pipeline.modelers.load import ImputedRound
from pipeline.modelers.model import build_measurement_model, extract_draws
from pipeline.modelers.records import ModelDesign
from pipeline.modelers.summarise import thin_draws

__all__ = [
    "FOLD_SEED_STRIDE",
    "FoldReimputer",
    "FoldReimputerFn",
    "FoldRounds",
    "ReimputationError",
    "ThetaFit",
    "ThetaFitter",
    "fit_fold_theta",
    "fold_seed",
    "load_fold_reimputer",
]

logger = structlog.get_logger()

# Distinct per fold, and far from the impute stage's own offsets (the theta
# fit's 7_000_000, round indices, the 2_000_00x streams) and from cv.py's fold
# seeds, so no fold's rounds share a random stream with the shared rounds or
# with another fold.
FOLD_SEED_STRIDE: Final[int] = 1_000_003


FoldReimputerFn = Callable[[np.ndarray, int], "FoldRounds"]


class ReimputationError(RuntimeError):
    """A fold's outcome-model fit or redraw could not be completed."""


@dataclass(frozen=True)
class ThetaFit:
    """One fold's converged outcome-model fit.

    Attributes:
        outcome: Thinned draws, ready for acceptance.
        beta_force_mean: Posterior mean of the land force slope.
        worst: ``{max_rhat, min_ess_bulk, divergences}`` of the accepted attempt.
    """

    outcome: OutcomeDraws
    beta_force_mean: float
    worst: dict[str, Any]


class ThetaFitter(Protocol):
    """Fits the outcome model with a per-battle likelihood weight (seam for tests)."""

    def __call__(
        self,
        model_design: ModelDesign,
        x_mu: np.ndarray,
        x_sd: np.ndarray,
        weight: np.ndarray,
        mp: ModelParams,
        seed: int,
        label: str,
    ) -> ThetaFit:
        """Fit and return the draws; raise :class:`ReimputationError` on non-convergence."""


@dataclass(frozen=True)
class FoldRounds:
    """One fold's re-imputed training rounds and what the redraw cost.

    Attributes:
        x_diffs: ``x_A - x_B`` per round, over the evaluate design's battles.
        stats: ``theta_beta_force_mean``, ``cap_hit_rate``, ``theta_fit_seconds``,
            ``rounds_seconds``, ``n_training_battles``.
    """

    x_diffs: list[np.ndarray]
    stats: dict[str, Any]


def fold_seed(base_seed: int, fold: int) -> int:
    """Seed of fold ``fold``'s redraw: the impute seed plus a fold component.

    Args:
        base_seed: Impute's base seed.
        fold: Fold index.

    Returns:
        A seed distinct for every fold and from the base seed.
    """
    return base_seed + FOLD_SEED_STRIDE * (fold + 1)


def fit_fold_theta(
    model_design: ModelDesign,
    x_mu: np.ndarray,
    x_sd: np.ndarray,
    weight: np.ndarray,
    mp: ModelParams,
    seed: int,
    label: str,
) -> ThetaFit:
    """Fit the outcome model with the model stage's priors and sampler.

    Args:
        model_design: The rounds-independent design the impute run used.
        x_mu: Impute-derived prior mean of ``x_A - x_B`` per battle.
        x_sd: Its sd.
        weight: Likelihood weight per ``model_design`` battle (0 = held out).
        mp: The model stage's parameters.
        seed: Sampler seed.
        label: Name for log lines.

    Returns:
        The converged fit.

    Raises:
        ReimputationError: If the fit did not converge after its one retry.
    """
    model = build_measurement_model(model_design, x_mu, x_sd, mp.priors, loglik_weight=weight)
    outcome = fit_with_retry(model, mp, seed=seed, label=label)
    if not outcome.converged:
        raise ReimputationError(
            f"{label}: the outcome-model fit did not converge (worst {outcome.worst}); "
            "no silent fallback to the shared rounds, which would leak"
        )
    draws = thin_draws(extract_draws(outcome.idata, model_design), mp.draws_kept_per_round)
    return ThetaFit(
        outcome=OutcomeDraws.from_draws(model_design, draws),
        beta_force_mean=float(np.mean(draws.beta_force)),
        worst=outcome.worst,
    )


def _theta_weight(
    model_design: ModelDesign, design: ModelDesign, evaluate_weight: np.ndarray
) -> np.ndarray:
    """Map the evaluate design's per-battle weight onto the theta design by battle id."""
    by_id = {int(b): float(w) for b, w in zip(design.battle_ids, evaluate_weight, strict=True)}
    missing = [int(b) for b in model_design.battle_ids if int(b) not in by_id]
    if missing:
        raise ReimputationError(
            f"{len(missing)} battles of the impute run's outcome model are not in the evaluate "
            f"design (first ids {missing[:5]}): re-run impute on the same data"
        )
    return np.array([by_id[int(b)] for b in model_design.battle_ids])


class FoldReimputer:
    """Redraws the training rounds of each cross-validation fold.

    Args:
        inputs: The impute stage's persisted outcome-free state.
        design: The evaluate stage's design (the one folds index).
        mp: Model parameters (priors and sampler of the theta fits).
        n_rounds: Rounds to redraw per fold.
        fitter: The outcome-model fit; replaceable in tests.
        recorded_priors_digest: The priors digest the rounds' manifests record
            (None for an older impute); a differing digest of ``mp`` is logged
            as a warning, since the fold thetas then target other priors.
    """

    def __init__(
        self,
        inputs: RefitInputs,
        design: ModelDesign,
        mp: ModelParams,
        n_rounds: int,
        fitter: ThetaFitter = fit_fold_theta,
        recorded_priors_digest: str | None = None,
    ) -> None:
        got = structural_hash(design)
        if got != inputs.design_hash:
            raise ReimputationError(
                f"the evaluate design hashes to {got} but the impute run's outcome-model design "
                f"to {inputs.design_hash}: the battles, sides or generals differ. Re-run impute "
                "on the same data and design parameters."
            )
        if n_rounds < 1:
            raise ValueError("n_rounds must be at least 1")
        own = model_priors_digest(mp)
        if own != recorded_priors_digest:
            # Not a refusal: a changed prior can be intended, but the fold thetas then
            # differ from the theta the shared rounds were accepted against.
            logger.warning(
                "evaluate_cv_theta_priors_mismatch",
                expected=own,
                recorded=recorded_priors_digest,
                hint="the fold outcome-model fits use other priors than the impute run's; "
                "re-run impute unless this is intended",
            )
        self._inputs = inputs
        # The persisted design carries covariate-mean camp credit shares. The evaluate
        # design's were filled from the substantive rounds, which saw every outcome.
        self._design = inputs.model_design
        self._evaluate_design = design
        self._mp = mp
        self._n_rounds = n_rounds
        self._fitter = fitter

    @property
    def cv_design(self) -> ModelDesign:
        """The design cross-validation must use: the impute run's, outcome-free in its camps.

        It has the evaluate design's structural hash (checked at construction).
        """
        return self._design

    @property
    def x_prior(self) -> tuple[np.ndarray, np.ndarray]:
        """The persisted impute-derived ``(x_mu, x_sd)`` per battle (outcome-free)."""
        return self._inputs.x_mu, self._inputs.x_sd

    def seed_for(self, fold: int) -> int:
        """The redraw seed of ``fold``."""
        return fold_seed(self._inputs.seed, fold)

    def __call__(self, folds: np.ndarray, fold: int) -> FoldRounds:
        """Fit ``theta_f`` and redraw the fold's rounds.

        Args:
            folds: Fold id per evaluate-design battle.
            fold: The held-out fold.

        Returns:
            The training ``x_diff`` rounds and per-fold statistics.

        Raises:
            ReimputationError: If ``theta_f`` did not converge.
        """
        inputs, seed = self._inputs, self.seed_for(fold)
        weight = _theta_weight(
            inputs.model_design, self._evaluate_design, train_weight(folds, fold)
        )
        start = time.perf_counter()
        theta = self._fitter(
            inputs.model_design,
            inputs.x_mu,
            inputs.x_sd,
            weight,
            self._mp,
            seed + THETA_FIT_SEED_OFFSET,
            f"cv_fold_{fold}_theta",
        )
        fit_seconds = time.perf_counter() - start

        start = time.perf_counter()
        plan = build_smc_plan(
            inputs.impute_design,
            inputs.model_design,
            theta.outcome,
            n_rounds=self._n_rounds,
            seed=seed,
            max_tries=inputs.max_tries,
            batch=inputs.batch,
        )
        train_ids = {
            int(b) for b, w in zip(inputs.model_design.battle_ids, weight, strict=True) if w > 0
        }
        # Held-out battles are left out of the plan, so they keep the plain
        # covariate draw: outcome-blind, delta applied after as in any round.
        plan = replace(plan, battles=tuple(b for b in plan.battles if b.battle_id in train_ids))
        rounds = draw_rounds(
            inputs.impute_design,
            inputs.post,
            n_rounds=self._n_rounds,
            seed=seed,
            mnar_delta=inputs.mnar_delta,
            shared=inputs.shared,
            smc=plan,
        )
        side_ids = [int(s) for s in inputs.impute_design.side_ids]
        imputed = [
            ImputedRound(
                index=j,
                run_id=0,
                scale="fold",
                log_troops=dict(zip(side_ids, (float(v) for v in rounds.values[j]), strict=True)),
            )
            for j in range(self._n_rounds)
        ]
        x_diffs = round_x_diffs(self._design, imputed)
        stats = {
            "theta_beta_force_mean": theta.beta_force_mean,
            "cap_hit_rate": 0.0 if rounds.smc_stats is None else rounds.smc_stats.cap_hit_rate,
            "theta_fit_seconds": fit_seconds,
            "rounds_seconds": time.perf_counter() - start,
            "n_training_battles": len(train_ids),
            "theta_worst": theta.worst,
        }
        logger.info("evaluate_cv_fold_reimputed", fold=fold, **stats)
        return FoldRounds(x_diffs, stats)


def load_fold_reimputer(
    rounds: Sequence[ImputedRound],
    design: ModelDesign,
    mp: ModelParams,
    n_rounds: int,
    *,
    root: Path | None = None,
    fitter: ThetaFitter = fit_fold_theta,
) -> FoldReimputer | None:
    """Build the reimputer for substantive rounds; None for covariate rounds.

    Args:
        rounds: The rounds read from disk.
        design: The evaluate design.
        mp: Model parameters.
        n_rounds: Rounds to redraw per fold.
        root: Directory holding the refit inputs; default ``mp.imputed_root/mp.scale``.
        fitter: The outcome-model fit.

    Returns:
        The reimputer, or None if no round is substantive.

    Raises:
        ValueError: If a substantive round records no refit inputs, rounds
            disagree about them, or the file does not match its recorded hash.
        FileNotFoundError: If the recorded file is missing.
    """
    substantive = [r for r in rounds if r.outcome_conditioning == "substantive"]
    if not substantive:
        return None
    recorded = {(r.refit_file, r.refit_sha256) for r in substantive}
    if len(recorded) != 1:
        raise ValueError(
            "substantive rounds disagree on their per-fold re-imputation inputs "
            f"({sorted(map(str, recorded))}): re-run impute so every round is from one run."
        )
    ((name, sha),) = recorded
    if name is None or sha is None:
        raise ValueError(
            "per-fold re-imputation needs the refit inputs the impute stage writes beside "
            "substantive rounds, but these rounds' manifests record none (written by an "
            "older impute). Re-run impute, or set cv_reimpute: false with "
            "allow_cv_leak_substantive: true to accept the leak."
        )
    priors = {r.priors_digest for r in substantive}
    base = Path(mp.imputed_root) / mp.scale if root is None else root
    inputs = load_refit_inputs(base / name, sha)
    return FoldReimputer(
        inputs,
        design,
        mp,
        n_rounds,
        fitter,
        recorded_priors_digest=next(iter(priors)) if len(priors) == 1 else None,
    )
