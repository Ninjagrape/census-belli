"""Bound-only sides in impute: exact conditioning on "at least X" / "up to X" rows.

The conditioning is data augmentation: draw the rows' excess vector from its
truncated posterior, add the pseudo-observations, draw the battle. The tests pin
the sign convention, ``nu`` being a mean, exactness against numerical
integration and brute-force importance sampling, and that every path that draws a
battle (rounds, SMC proposals, covariate-only draws) conditions the same way.
"""

from __future__ import annotations

from pathlib import Path
from typing import Any

import numpy as np
import pytest
import structlog
import structlog.testing
from scipy.linalg import solve_triangular
from scipy.stats import exponnorm, kstest, norm

from pipeline.imputers.bounds import (
    BoundDiagnostics,
    SamplerCounts,
    condition_on_bounds,
    truncated_orthant_mvn,
)
from pipeline.imputers.conditional import (
    PosteriorSamples,
    battle_posterior,
    conditional_draw,
    covariate_draws,
    draw_rounds,
    round_context,
    select_draw_indices,
    side_means,
)
from pipeline.imputers.design import ImputeDesign, build_design
from pipeline.imputers.likelihood import likelihoods_from_draws, load_neutral_draws
from pipeline.imputers.priors import load_priors
from pipeline.imputers.records import BattleLikelihood, BoundModel, BoundRows, SideRow
from pipeline.imputers.smc import _battle_static, marginal_proposer
from tests.unit.test_impute_likelihood import write_draws

PRIORS = load_priors("config/imputation_priors.yaml")
NU_AT_LEAST = 0.07
NU_UP_TO = 0.26


def _side(
    side_id: int,
    battle_id: int,
    *,
    commander: str = "unknown",
    mnar: bool = False,
) -> SideRow:
    return SideRow(
        side_id=side_id,
        battle_id=battle_id,
        year=1805,
        outcome=None,
        battle_type=None,
        is_defender=None,
        polity_key="unknown",
        commander_key=commander,
        mnar=mnar,
    )


def _bounds(
    side_ids: tuple[int, ...],
    z: list[float],
    direction: list[int],
    sd: list[float],
    local: np.ndarray | None = None,
) -> BoundRows:
    nan = np.full(len(side_ids), np.nan)
    return BoundRows(
        side_ids=side_ids,
        z=np.array(z),
        z_loading=None,
        direction=np.array(direction),
        sd=np.array(sd),
        ref_lo=nan,
        ref_hi=nan,
        local=local,
    )


def _post(
    *,
    a_era: float = 10.0,
    tau_b: float = 0.5,
    sigma: float = 0.5,
    tau_c: float | None = None,
    n_commanders: int = 0,
) -> PosteriorSamples:
    n_eras = len(PRIORS.era_names)
    return PosteriorSamples(
        a_era=np.full((1, n_eras), a_era),
        beta_out=None,
        beta_type=None,
        beta_def=None,
        v_polity=None,
        c_cmd=None if tau_c is None else np.zeros((1, n_commanders)),
        tau_p=None,
        tau_c=None if tau_c is None else np.array([tau_c]),
        tau_b=np.array([tau_b]),
        sigma=np.array([sigma]),
        n_chains=1,
        n_draws=1,
    )


def _model(nu_up_to: float = NU_UP_TO, nu_at_least: float = NU_AT_LEAST) -> BoundModel:
    return BoundModel("exgaussian", np.full(5, nu_up_to), np.full(5, nu_at_least))


def _gaussian_battle(mean: np.ndarray, cov: np.ndarray, m: int) -> tuple[np.ndarray, np.ndarray]:
    return np.tile(mean, (m, 1)), np.tile(np.linalg.inv(cov), (m, 1, 1))


def _draw_y(
    mean: np.ndarray,
    precision: np.ndarray,
    rows: BoundRows,
    z: np.ndarray,
    inv_nu: np.ndarray,
    rng: np.random.Generator,
) -> tuple[np.ndarray, np.ndarray]:
    """Condition each candidate on the rows, then draw the battle; also return ``e``."""
    mean_post, precision_post, e, _ = condition_on_bounds(mean, precision, rows, z, inv_nu, rng)
    chol = np.linalg.cholesky(precision_post)
    noise = np.linalg.solve(chol.transpose(0, 2, 1), rng.standard_normal(mean.shape + (1,)))
    return mean_post + noise[..., 0], e


def _one_side_rows(direction: int, z: float, sd: float) -> BoundRows:
    return _bounds((1,), [z], [direction], [sd], np.array([0]))


def test_nu_is_the_exponential_mean_not_a_rate() -> None:
    # Vague prior and a tiny noise sd: the posterior of the excess is its own prior,
    # exponential with mean nu. Read as a rate it would have mean 1 / 0.5 = 2.
    rng = np.random.default_rng(0)
    m = 40_000
    mean, precision = _gaussian_battle(np.array([0.0]), np.array([[1e4]]), m)
    rows = _one_side_rows(+1, 0.0, 0.01)

    y, e = _draw_y(mean, precision, rows, np.array([0.0]), np.array([1 / 0.5]), rng)

    assert e.mean() == pytest.approx(0.5, abs=0.02)
    assert (y[:, 0] - 0.0).mean() == pytest.approx(0.5, abs=0.02)
    assert not 1.8 < e.mean() < 2.2


@pytest.mark.parametrize("direction", [+1, -1])
def test_one_sided_draw_matches_the_numerically_integrated_posterior(direction: int) -> None:
    rng = np.random.default_rng(1)
    prior_mean, prior_var, z, sd, nu = 0.3, 0.25, 0.0, 0.2, 0.4
    m = 20_000
    mean, precision = _gaussian_battle(np.array([prior_mean]), np.array([[prior_var]]), m)
    rows = _one_side_rows(direction, z, sd)

    y, _ = _draw_y(mean, precision, rows, np.array([z]), np.array([1 / nu]), rng)

    grid = np.linspace(-6.0, 7.0, 40_001)
    # ExGaussian likelihood of the stated figure given y, exactly reconcile's: "up to"
    # is log X ~ ExG(y, sd, nu); "at least" is -log X ~ ExG(-y, sd, nu).
    if direction < 0:
        likelihood = exponnorm.pdf(z, nu / sd, loc=grid, scale=sd)
    else:
        likelihood = exponnorm.pdf(-z, nu / sd, loc=-grid, scale=sd)
    density = norm.pdf(grid, prior_mean, np.sqrt(prior_var)) * likelihood
    cdf = np.cumsum(density)
    cdf /= cdf[-1]

    result = kstest(y[:, 0], lambda x: np.interp(x, grid, cdf))

    assert result.pvalue > 0.001


@pytest.mark.parametrize(("direction", "sign"), [(+1, +1), (-1, -1)])
def test_a_prior_on_the_wrong_side_still_puts_the_draw_on_the_stated_side(
    direction: int, sign: int
) -> None:
    rng = np.random.default_rng(2)
    nu, sd, z = 0.07, 0.02, 0.0
    m = 20_000
    wrong_side_mean = -5.0 * sign
    mean, precision = _gaussian_battle(np.array([wrong_side_mean]), np.array([[400.0]]), m)

    y, _ = _draw_y(
        mean, precision, _one_side_rows(direction, z, sd), np.array([z]), np.array([1 / nu]), rng
    )

    # "at least": y = z + e + noise sits above z - nu; "up to" mirrors it. Reversing
    # the sign convention would put these draws below (above) the figure instead.
    assert np.mean(sign * (y[:, 0] - z) > -nu) > 0.99
    assert sign * (y[:, 0] - z).mean() == pytest.approx(nu, abs=0.01)


def test_two_bound_sides_match_importance_sampling_and_sequential_conditioning_does_not() -> None:
    rng = np.random.default_rng(3)
    cov = 0.2 * np.eye(2) + np.ones((2, 2))
    z = np.array([0.8, -0.2])
    sd = np.array([0.3, 0.3])
    nu = 0.5
    mean, precision = _gaussian_battle(np.zeros(2), cov, 40_000)
    both = _bounds((1, 2), list(z), [1, 1], list(sd), np.array([0, 1]))

    y, _ = _draw_y(mean, precision, both, z, np.full(2, 1 / nu), rng)

    # Brute force: prior draws weighted by the product of the two ExGaussian likelihoods.
    prior = rng.multivariate_normal(np.zeros(2), cov, size=1_000_000)
    weight = np.ones(len(prior))
    for j in range(2):
        weight *= exponnorm.pdf(-z[j], nu / sd[j], loc=-prior[:, j], scale=sd[j])
    weight /= weight.sum()
    is_mean = weight @ prior
    is_cov = ((prior - is_mean).T * weight) @ (prior - is_mean)

    np.testing.assert_allclose(y.mean(axis=0), is_mean, atol=0.02)
    np.testing.assert_allclose(np.cov(y.T), is_cov, atol=0.02)

    # The naive version conditions on row 1, fixes its excess and conditions on row 2.
    first = _bounds((1,), [z[0]], [1], [sd[0]], np.array([0]))
    second = _bounds((2,), [z[1]], [1], [sd[1]], np.array([1]))
    mean1, precision1, _, _ = condition_on_bounds(
        mean, precision, first, z[:1], np.array([1 / nu]), rng
    )
    naive, _ = _draw_y(mean1, precision1, second, z[1:], np.array([1 / nu]), rng)
    assert abs(naive.mean(axis=0)[0] - is_mean[0]) > 0.03
    assert abs(np.cov(naive.T)[0, 0] - is_cov[0, 0]) > 0.015


def _bound_design(
    sides: list[SideRow],
    bounds: BoundRows,
    point: tuple[tuple[int, ...], list[float], list[float]] | None = None,
    model: BoundModel | None = None,
) -> ImputeDesign:
    side_ids, m, p = point if point is not None else ((), [], [])
    lik = BattleLikelihood(
        sides[0].battle_id,
        side_ids,
        np.array(m, dtype=float),
        np.diag(p) if p else np.empty((0, 0)),
        "reconcile",
        None,
        bounds,
    )
    return build_design(sides, [lik], PRIORS, bound=model or _model())


def test_an_unseen_commander_is_integrated_not_fixed_at_one_prior_draw() -> None:
    # Battle 1's only side is bound-only with a commander no observed side carries (sd 3).
    # Its marginal prior is N(a_era, sigma^2 + tau_b^2 + tau_c^2), so the draw must follow
    # that prior times the bound's likelihood. One fixed prior draw of the commander
    # effect gives a different law: a tight prior that mostly ignores the bound, or that
    # the bound pushes onto the floor, depending on the draw.
    sides = [_side(1, 1, commander="ghost"), _side(2, 2, commander="seen")]
    bound_battle = BattleLikelihood(
        1,
        (),
        np.empty(0),
        np.empty((0, 0)),
        "reconcile",
        None,
        _bounds((1,), [9.0], [1], [0.5]),
    )
    seen_battle = BattleLikelihood(2, (2,), np.array([10.0]), np.array([[4.0]]), "reconcile")
    design = build_design(sides, [bound_battle, seen_battle], PRIORS, bound=_model(nu_at_least=0.3))
    tau_b, sigma, tau_c, z, sd, nu = 0.3, 0.3, 3.0, 9.0, 0.5, 0.3
    post = _post(a_era=10.0, tau_b=tau_b, sigma=sigma, tau_c=tau_c, n_commanders=1)

    integrated, fixed = [], []
    for seed in range(1500):
        rng = np.random.default_rng([5, seed])
        ctx = round_context(design, post, 0, rng, None, None)
        assert ctx.bound is not None
        integrated.append(
            conditional_draw(design, ctx.means, ctx.tau_b, ctx.sigma, rng, None, ctx.bound)[0]
        )
        # What a fixed prior draw of the effect does: keep it in the mean, add no variance.
        pinned = type(ctx.bound)(
            nu=ctx.bound.nu, unseen=np.zeros(2), tau_p=0.0, tau_c=0.0, diagnostics=None
        )
        fixed.append(
            conditional_draw(design, ctx.means, ctx.tau_b, ctx.sigma, rng, None, pinned)[0]
        )

    grid = np.linspace(-12.0, 32.0, 60_001)
    total_sd = np.sqrt(sigma**2 + tau_b**2 + tau_c**2)
    density = norm.pdf(grid, 10.0, total_sd) * exponnorm.pdf(-z, nu / sd, loc=-grid, scale=sd)
    cdf = np.cumsum(density)
    cdf /= cdf[-1]

    assert kstest(integrated, lambda x: np.interp(x, grid, cdf)).pvalue > 0.001
    assert kstest(fixed, lambda x: np.interp(x, grid, cdf)).pvalue < 1e-4


def test_the_smc_proposer_matches_the_conditional_draw_for_a_bound_battle() -> None:
    sides = [_side(1, 1), _side(2, 1)]
    design = _bound_design(
        sides,
        _bounds((2,), [10.6], [1], [0.3]),
        point=((1,), [9.2], [3.0]),
    )
    post = _post(a_era=10.0, tau_b=0.7, sigma=0.5)
    rng = np.random.default_rng(6)
    ctx = round_context(design, post, 0, rng, None, None)
    block = design.battles[0]
    propose = marginal_proposer(_battle_static(design, block), block, post, ctx, np.zeros(2), rng)

    proposed = propose(20_000)
    plain = np.array(
        [
            conditional_draw(design, ctx.means, ctx.tau_b, ctx.sigma, rng, None, ctx.bound)
            for _ in range(6_000)
        ]
    )

    np.testing.assert_allclose(proposed.mean(axis=0), plain.mean(axis=0), atol=0.03)
    np.testing.assert_allclose(proposed.std(axis=0), plain.std(axis=0), rtol=0.05)
    assert np.corrcoef(proposed.T)[0, 1] == pytest.approx(np.corrcoef(plain.T)[0, 1], abs=0.04)
    # And it really is conditioned: the floor side sits above its bound, unlike the prior.
    assert proposed[:, 1].mean() > 10.6 - 0.1


def _legacy_rounds(design: ImputeDesign, post: PosteriorSamples, n: int, seed: int) -> np.ndarray:
    """The pre-bound conditional draw, rebuilt from the functions it was made of."""
    out = np.empty((n, design.n_sides))
    for j, flat in enumerate(select_draw_indices(post.n_chains, post.n_draws, n)):
        rng = np.random.default_rng([seed, j])
        means = side_means(post, flat, design, rng)
        for battle in design.battles:
            mean, chol = battle_posterior(
                battle, means, float(post.tau_b[flat]), float(post.sigma[flat]), None
            )
            noise = solve_triangular(chol.T, rng.standard_normal(len(mean)), lower=False)
            out[j, battle.rows] = mean + noise
    return out


def _file_with_bounds(path: Path, *, with_keys: bool) -> Path:
    extra: dict[str, Any] = {}
    if with_keys:
        extra = {
            "bnd_version": np.int64(1),
            "bnd_side_pos": np.array([2]),
            "bnd_log_x": np.array([9.5]),
            "bnd_dir": np.array([1], dtype=np.int8),
            "bnd_c_mean": np.array([0.1]),
            "bnd_c_loadings": np.zeros((1, 0)),
            "bnd_sd": np.array([0.3]),
            "bnd_nu_upper_draws": np.full(40, np.nan),
            "bnd_nu_lower_draws": np.full(40, 0.07),
        }
    return write_draws(
        path,
        side_ids=(1, 2, 3),
        battle_ids=(1, 1, 2),
        has_point=(True, True, False),
        theta=extra,
    )


def test_a_file_without_bound_keys_warns_and_draws_exactly_as_before(tmp_path: Path) -> None:
    sides = [_side(1, 1), _side(2, 1), _side(3, 2)]
    neutral = load_neutral_draws(_file_with_bounds(tmp_path / "old.npz", with_keys=False))

    with structlog.testing.capture_logs() as logs:
        liks, stats = likelihoods_from_draws(neutral, {1, 2, 3})

    assert any(entry["event"] == "impute_bound_rows_absent" for entry in logs)
    assert stats.bound is None and all(lik.bounds is None for lik in liks)
    design = build_design(sides, liks, PRIORS, bound=stats.bound)
    post = _post()
    rounds = draw_rounds(design, post, n_rounds=4, seed=11, mnar_delta=0.0)
    np.testing.assert_array_equal(rounds.values, _legacy_rounds(design, post, 4, 11))
    assert rounds.bound_summary is None

    # The same file with the keys and bound_likelihood_in_impute: off is the same dataset.
    keyed = load_neutral_draws(_file_with_bounds(tmp_path / "new.npz", with_keys=True))
    off_liks, off_stats = likelihoods_from_draws(keyed, {1, 2, 3}, bound_mode="off")
    off_design = build_design(sides, off_liks, PRIORS, bound=off_stats.bound)
    np.testing.assert_array_equal(
        draw_rounds(off_design, post, n_rounds=4, seed=11, mnar_delta=0.0).values,
        rounds.values,
    )
    on_liks, on_stats = likelihoods_from_draws(keyed, {1, 2, 3})
    assert on_stats.bound is not None
    assert [lik.battle_id for lik in on_liks] == [1, 2]  # battle 2 has only a bound row
    assert on_liks[1].side_ids == ()


def test_the_mnar_delta_does_not_shift_a_bound_conditioned_side() -> None:
    sides = [_side(1, 1), _side(2, 1, mnar=True), _side(3, 1, mnar=True)]
    design = _bound_design(
        sides,
        _bounds((2,), [10.0], [1], [0.3]),
        point=((1,), [9.5], [3.0]),
    )
    post = _post()

    plain = draw_rounds(design, post, n_rounds=5, seed=4, mnar_delta=0.0)
    shifted = draw_rounds(design, post, n_rounds=5, seed=4, mnar_delta=0.4)

    assert design.mnar_shift_rows.tolist() == [False, False, True]
    np.testing.assert_array_equal(shifted.values[:, 1], plain.values[:, 1])
    np.testing.assert_allclose(shifted.values[:, 2], plain.values[:, 2] + 0.4)


def test_covariate_draws_condition_on_the_bound_like_the_proposals() -> None:
    sides = [_side(1, 1), _side(2, 1)]
    bounds = _bounds((2,), [12.0], [1], [0.3])
    with_bound = _bound_design(sides, bounds, point=((1,), [9.0], [4.0]))
    without = build_design(
        sides,
        [BattleLikelihood(1, (1,), np.array([9.0]), np.array([[4.0]]), "reconcile")],
        PRIORS,
    )
    post = _post(a_era=9.0, tau_b=0.5, sigma=0.5)

    bounded = covariate_draws(with_bound, post, n_draws=300, seed=8)
    plain = covariate_draws(without, post, n_draws=300, seed=8)

    # x_diff = y_A - y_B for the floor side B: the floor pulls y_B up by roughly the gap.
    shift = (plain[:, 0] - plain[:, 1]).mean() - (bounded[:, 0] - bounded[:, 1]).mean()
    assert shift > 1.5
    assert bounded[:, 1].mean() > 11.5


def test_sampler_counts_split_exponential_rejection_from_mixed_tilt_gibbs() -> None:
    rng = np.random.default_rng(11)
    m = 50
    cov = np.tile(np.eye(2), (m, 1, 1))
    # Every tilt b = -Q mean is positive: exponential-envelope rejection takes all of it.
    _, tilted = truncated_orthant_mvn(np.tile([-3.0, -3.0], (m, 1)), cov, rng)
    # A ceiling far below its prior (b = [-2, 8] has a non-positive entry) and
    # essentially zero untruncated acceptance: every candidate reaches Gibbs.
    e, mixed = truncated_orthant_mvn(np.tile([2.0, -8.0], (m, 1)), cov, rng)

    assert tilted == SamplerCounts(exponential=m)
    assert mixed == SamplerCounts(gibbs=m)
    assert (e > 0).all()


def test_gibbs_is_counted_per_battle_and_warned_once_per_round() -> None:
    diag = BoundDiagnostics()
    battle_a, battle_b = (1, 2), (3, 4)
    with structlog.testing.capture_logs() as logs:
        for _ in range(3):  # three propose calls of one round
            diag.record_sampler(battle_a, SamplerCounts(gibbs=10))
        diag.record_sampler(battle_b, SamplerCounts(exponential=7, gibbs=2))
        diag.flush_round()
        diag.flush_round()  # an empty round logs nothing
        diag.record_sampler(battle_a, SamplerCounts(gibbs=5, untruncated=1))
        diag.flush_round()

    warnings = [r for r in logs if r["event"] == "impute_bound_mvn_gibbs"]
    assert [(w["battles"], w["candidates"]) for w in warnings] == [(2, 32), (1, 5)]
    summary = diag.summary()
    assert summary["gibbs_battles"] == 2
    assert summary["gibbs_battle_rounds"] == 3
    assert summary["gibbs_candidates"] == 37
    assert summary["exponential_rejection_candidates"] == 7
    assert summary["untruncated_rejection_candidates"] == 1
