"""The outcome-model fit that gives each round its theta (H1 of handover-log 44, 18.11).

Order, all before any round is drawn:

1. The covariate model has been sampled (no ``beta_out``).
2. ``S`` covariate-only side vectors are drawn across its posterior, with the
   reconcile shift and the MNAR delta as in the rounds.
3. A model design is built that depends on no imputed round: a merged camp's
   credit shares come from the covariate-only mean log troops of members with
   no reconcile estimate.
4. Each included battle's ``x_A - x_B`` is moment-matched over those draws
   (camps by log-sum-exp, so a camp's difference is exact per draw), giving
   ``(mu_b, sd_b)``.
5. The joint latent model is fitted with that as its ``x_diff`` prior
   (:func:`pipeline.modelers.model.build_measurement_model`), with the model
   stage's priors and sampler settings. Its prior is the impute model's own,
   not the cruder ``N(0, sqrt(2) sigma_w)`` of the circularity comparator.
"""

from __future__ import annotations

from collections.abc import Sequence
from dataclasses import dataclass
from typing import Any, Final

import numpy as np
import structlog

from pipeline.imputers.conditional import PosteriorSamples, covariate_draws
from pipeline.imputers.design import ImputeDesign
from pipeline.imputers.likelihood import SharedError
from pipeline.imputers.smc import OutcomeDraws, side_vectors_to_model
from pipeline.modelers.config import ModelParams
from pipeline.modelers.design import build_design
from pipeline.modelers.fitting import fit_with_retry
from pipeline.modelers.load import ImputedRound, fill_camp_log_troops
from pipeline.modelers.model import PosteriorDraws, build_measurement_model, extract_draws
from pipeline.modelers.records import ModelDesign, SideInput
from pipeline.modelers.summarise import thin_draws

__all__ = ["OutcomeFit", "fit_outcome_model", "moment_match_x_diff", "theta_summary"]

logger = structlog.get_logger()

# Apart from every round's and reconcile's offsets, so the theta fit never shares a seed.
THETA_FIT_SEED_OFFSET: Final[int] = 7_000_000
# A battle whose two sides are the same draw would have sd 0; the latent needs a positive scale.
MIN_X_SD: Final[float] = 1e-3


@dataclass(frozen=True)
class OutcomeFit:
    """A converged outcome-model fit.

    Attributes:
        design: The rounds-independent model design it was fitted on.
        outcome: Its thinned draws, ready for acceptance.
        worst: ``{max_rhat, min_ess_bulk, divergences}`` of the accepted attempt.
        x_mu: The moment-matched prior means per battle.
        x_sd: The prior sds per battle.
        draws: The thinned posterior draws (skills, ``sigma_skill``, ``beta_def`` ...).
    """

    design: ModelDesign
    outcome: OutcomeDraws
    worst: dict[str, Any]
    x_mu: np.ndarray
    x_sd: np.ndarray
    draws: PosteriorDraws


def theta_summary(draws: PosteriorDraws, *, defender_term_used: bool) -> dict[str, Any]:
    """Posterior mean and sd of the full-corpus outcome model's headline parameters.

    Read-only on the thinned draws the fit already produced, so it cannot move
    any imputed value. It exists so a reviewer can check the model stage's
    pooled ``beta_force`` against the theta impute conditioned on.

    Args:
        draws: The thinned posterior draws of the full-corpus fit.
        defender_term_used: Whether the design has a defender coefficient;
            otherwise ``beta_def`` is a column of zeros, not an estimate.

    Returns:
        ``n_draws`` (thinned, not the raw sampler total), ``defender_term_used``
        and ``{mean, sd}`` for ``beta_force``, ``sigma_skill`` and ``beta_def``.
    """

    def stats(values: np.ndarray) -> dict[str, float]:
        return {"mean": float(np.mean(values)), "sd": float(np.std(values, ddof=1))}

    return {
        "n_draws": int(draws.n_draws),
        "defender_term_used": defender_term_used,
        "beta_force": stats(draws.beta_force),
        "sigma_skill": stats(draws.sigma_skill),
        "beta_def": stats(draws.beta_def),
    }


def moment_match_x_diff(
    model_design: ModelDesign, impute_design: ImputeDesign, draws: np.ndarray
) -> tuple[np.ndarray, np.ndarray]:
    """Mean and sd of ``x_A - x_B`` per model battle over covariate-only draws.

    Args:
        model_design: The model design.
        impute_design: The impute design (side ids per column of ``draws``).
        draws: ``(S, n_impute_sides)`` covariate-only log troops.

    Returns:
        ``(mu, sd)``, each ``(n_battles,)``; ``sd`` is floored at ``MIN_X_SD``.

    Raises:
        ValueError: With fewer than two draws, or if a model side is not imputed.
    """
    if draws.shape[0] < 2:
        raise ValueError("moment matching needs at least two covariate-only draws")
    row_of_side = {int(s): i for i, s in enumerate(impute_design.side_ids)}
    x = side_vectors_to_model(model_design, row_of_side, draws)
    diff = x[:, model_design.side_a] - x[:, model_design.side_b]
    return diff.mean(axis=0), np.maximum(diff.std(axis=0, ddof=1), MIN_X_SD)


def fit_outcome_model(
    impute_design: ImputeDesign,
    post: PosteriorSamples,
    shared: SharedError | None,
    side_inputs: Sequence[SideInput],
    mp: ModelParams,
    *,
    n_covariate_draws: int,
    seed: int,
    mnar_delta: float = 0.0,
) -> OutcomeFit | None:
    """Fit the outcome model that conditions the rounds.

    Args:
        impute_design: The impute design.
        post: The covariate model's posterior (``beta_out`` absent).
        shared: Reconcile's shared parameter draws, or None.
        side_inputs: The model stage's side rows (the same loader and subset).
        mp: The model stage's parameters: design thresholds, priors, sampler
            and write thresholds.
        n_covariate_draws: ``S``, the covariate-only draws behind the moments.
        seed: Impute's base seed.
        mnar_delta: The MNAR delta the rounds will apply; it shifts the
            covariate draws behind the x prior so theta and rounds agree.

    Returns:
        The fit, or None if it did not converge (after the one retry). The
        caller must then write no rounds, as for a non-converged covariate fit.
    """
    cov = covariate_draws(
        impute_design,
        post,
        n_draws=n_covariate_draws,
        seed=seed,
        shared=shared,
        mnar_delta=mnar_delta,
    )
    mean_log = cov.mean(axis=0)
    # One pseudo-round holding the covariate-only means: fill_camp_log_troops
    # then gives a measured-less member of a 3+ side battle its mean, exactly as
    # the model stage does with its mean over imputed rounds.
    pseudo = ImputedRound(
        index=0,
        run_id=0,
        scale="covariate",
        log_troops={
            int(s): float(v) for s, v in zip(impute_design.side_ids, mean_log, strict=True)
        },
    )
    model_design = build_design(fill_camp_log_troops(side_inputs, [pseudo]), mp.design)
    if model_design.n_battles == 0:
        logger.warning("impute_smc_no_included_battles", hint="model design is empty")
        return None
    x_mu, x_sd = moment_match_x_diff(model_design, impute_design, cov)
    model = build_measurement_model(model_design, x_mu, x_sd, mp.priors)
    outcome = fit_with_retry(
        model, mp, seed=seed + THETA_FIT_SEED_OFFSET, label="impute_outcome_model"
    )
    if not outcome.converged:
        logger.error(
            "impute_outcome_model_not_converged",
            worst=outcome.worst,
            hint="no rounds written; see the impute diagnostics",
        )
        return None
    draws = thin_draws(extract_draws(outcome.idata, model_design), mp.draws_kept_per_round)
    return OutcomeFit(
        design=model_design,
        outcome=OutcomeDraws.from_draws(model_design, draws),
        worst=outcome.worst,
        x_mu=x_mu,
        x_sd=x_sd,
        draws=draws,
    )
