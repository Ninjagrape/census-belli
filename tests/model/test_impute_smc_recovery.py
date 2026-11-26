"""Recovery for outcome-conditioned (SMC-FCS) imputation with the real samplers.

The synthetic corpus of :mod:`tests.model.smc_sim` has beta_force 1.0 (naval +0.4),
sigma_skill 0.9, beta_def 0.5, an anonymous latent side, merged camps and about 35%
of two-sided sides missing at random. Both imputation modes are fitted for real
(the covariate model, then in substantive mode the outcome-model fit that gives each
round its theta), the model stage's per-round fit is run on each mode's rounds, and
the pooled land slopes are compared with truth. Covariate mode must be attenuated;
substantive mode must recover beta_force within tolerance and the outcome-model fit
must recover sigma_skill and beta_def.

The fast known-theta version lives in ``tests/unit/test_impute_smc.py``.
"""

from __future__ import annotations

import numpy as np
import pytest

from pipeline.imputers.conditional import PosteriorSamples, draw_rounds, extract_posterior
from pipeline.imputers.model import build_model as build_impute_model
from pipeline.imputers.smc import build_smc_plan, side_vectors_to_model
from pipeline.imputers.smc_theta import fit_outcome_model
from pipeline.modelers.config import load_model_params
from pipeline.modelers.fitting import fit_with_retry
from pipeline.modelers.model import build_model, extract_draws
from pipeline.reconcilers.model import SamplerSettings, sample
from tests.model.smc_sim import SmcWorld, simulate_world

pytestmark = [pytest.mark.model, pytest.mark.slow]

SEED = 20261126
N_ROUNDS = 8
IMPUTE_SETTINGS = SamplerSettings(
    draws=500, tune=500, chains=2, cores=1, target_accept=0.9, random_seed=SEED
)
MODEL_OVERRIDES = {
    "sampler": {"draws": 500, "tune": 500, "chains": 2, "cores": 1, "random_seed": SEED},
    "write": {"max_rhat": 1.05, "min_ess_bulk": 150.0, "max_divergences": 5},
    "pooling": {"draws_kept_per_round": 200},
}


def _impute_posterior(world: SmcWorld, mode: str) -> tuple[object, PosteriorSamples]:
    design = world.impute_design(mode)
    idata = sample(build_impute_model(design), IMPUTE_SETTINGS)
    return design, extract_posterior(idata, design)


def _round_beta_force(world: SmcWorld, values: np.ndarray, mp) -> np.ndarray:  # type: ignore[no-untyped-def]
    """Posterior mean beta_force of each round, from the model stage's own per-round fit."""
    design = world.model_design
    row_of_side = {row.side_id: i for i, row in enumerate(world.side_rows)}
    x = side_vectors_to_model(design, row_of_side, values)
    x_diff = x[:, design.side_a] - x[:, design.side_b]
    means = []
    for j, row in enumerate(x_diff):
        outcome = fit_with_retry(
            build_model(design, row, mp.priors), mp, seed=SEED + j, label=f"smc_test_round_{j}"
        )
        assert outcome.converged
        means.append(float(extract_draws(outcome.idata, design).beta_force.mean()))
    return np.array(means)


def test_substantive_recovers_beta_force_and_the_outcome_model_recovers_its_parameters() -> None:
    world = simulate_world(11, n_battles=500)
    truth = world.truth
    mp = load_model_params(MODEL_OVERRIDES)

    cov_design, cov_post = _impute_posterior(world, "covariate")
    covariate_rounds = draw_rounds(
        cov_design,  # type: ignore[arg-type]
        cov_post,
        n_rounds=N_ROUNDS,
        seed=SEED,
        mnar_delta=0.0,
    )

    sub_design, sub_post = _impute_posterior(world, "substantive")
    assert sub_post.beta_out is None
    fit = fit_outcome_model(
        sub_design,  # type: ignore[arg-type]
        sub_post,
        None,
        world.side_inputs,
        mp,
        n_covariate_draws=100,
        seed=SEED,
    )
    assert fit is not None, "the outcome-model fit did not converge"
    plan = build_smc_plan(
        sub_design,  # type: ignore[arg-type]
        fit.design,
        fit.outcome,
        n_rounds=N_ROUNDS,
        seed=SEED,
    )
    substantive_rounds = draw_rounds(
        sub_design,  # type: ignore[arg-type]
        sub_post,
        n_rounds=N_ROUNDS,
        seed=SEED,
        mnar_delta=0.0,
        smc=plan,
    )

    covariate_slopes = _round_beta_force(world, covariate_rounds.values, mp)
    substantive_slopes = _round_beta_force(world, substantive_rounds.values, mp)
    covariate = float(covariate_slopes.mean())
    substantive = float(substantive_slopes.mean())
    theta = fit.draws
    # Rubin: the pooled slope's Monte Carlo error is sqrt((1 + 1/m) B / m) with B the
    # between-round variance of the per-round slope, so that is the yardstick for how far
    # the pooled slope may sit from the theta its rounds were conditioned on.
    m = len(substantive_slopes)
    between = float(substantive_slopes.var(ddof=1))
    tolerance = 2.0 * float(np.sqrt((1.0 + 1.0 / m) * between / m))
    gap = abs(substantive - float(theta.beta_force.mean()))
    print(
        f"\nrecovery (fitted): truth beta_force {truth.beta_force}, covariate {covariate:.3f}, "
        f"substantive {substantive:.3f}; outcome-model fit: beta_force "
        f"{theta.beta_force.mean():.3f}, sigma_skill {theta.sigma_skill.mean():.3f} "
        f"(truth {truth.sigma_skill}), beta_def {theta.beta_def.mean():.3f} "
        f"(truth {truth.beta_def}); |pooled - theta| {gap:.3f} vs 2 se {tolerance:.3f} "
        f"(B {between:.5f}, m {m})"
    )

    assert substantive_rounds.smc_stats is not None
    assert substantive_rounds.smc_stats.cap_hit_rate < 0.01
    assert covariate < truth.beta_force - 0.1  # attenuated
    assert gap < tolerance
    # One corpus of 500 battles: the gap to covariate mode is small next to the known-theta
    # check (unit suite), so only its sign is asserted; the numbers are printed above.
    assert substantive > covariate
    assert abs(float(theta.beta_force.mean()) - truth.beta_force) < 0.15
    assert abs(float(theta.sigma_skill.mean()) - truth.sigma_skill) < 0.35
    assert abs(float(theta.beta_def.mean()) - truth.beta_def) < 0.35
