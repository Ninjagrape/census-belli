"""Unit tests for outcome-conditioned imputation (SMC-FCS): no database, no sampler.

The recovery test feeds the acceptance step the true outcome-model parameters, so
it checks the imputation draws and nothing else; ``tests/model/test_impute_smc_recovery.py``
does the same with fitted parameters.
"""

from __future__ import annotations

import json
from collections.abc import Callable
from dataclasses import replace
from pathlib import Path

import numpy as np
import pytest
import structlog
from numpy.typing import ArrayLike
from scipy.stats import kstest

from pipeline.evaluators.config import EvaluateParams
from pipeline.evaluators.cv import check_cv_leak
from pipeline.imputers.conditional import (
    COVARIATE_STREAM,
    SMC_ACCEPT_STREAM,
    SMC_THETA_STREAM,
    THETA_STREAM,
    PosteriorSamples,
    RoundSet,
    battle_posterior,
    covariate_draws,
    draw_rounds,
)
from pipeline.imputers.design import ImputeDesign
from pipeline.imputers.design import build_design as build_impute_design
from pipeline.imputers.model import build_model
from pipeline.imputers.outputs import write_rounds
from pipeline.imputers.priors import ImputeParams
from pipeline.imputers.records import BattleLikelihood, SideRow
from pipeline.imputers.smc import (
    OutcomeDraws,
    SmcStats,
    acceptance_probability,
    build_smc_plan,
    draw_accepted,
)
from pipeline.imputers.smc_theta import MIN_X_SD, moment_match_x_diff, theta_summary
from pipeline.modelers.config import load_model_params, model_params_digest
from pipeline.modelers.design import build_design as build_model_design
from pipeline.modelers.design import outcome_digest, structural_hash
from pipeline.modelers.load import (
    ImputedRound,
    check_round_design,
    read_rounds,
    warn_round_digests,
)
from pipeline.modelers.model import PosteriorDraws, build_measurement_model
from pipeline.modelers.ordinal import category_probs
from pipeline.modelers.priors import ModelPriors
from pipeline.modelers.records import DesignParams, ModelDesign, SideInput
from tests.model.smc_sim import PRIORS, SIGMA, TAU_B, SmcWorld, simulate_world
from tests.unit.modelers_helpers import battle, side


def _row(side_id: int, battle_id: int, *, mnar: bool = False) -> SideRow:
    return SideRow(
        side_id=side_id,
        battle_id=battle_id,
        year=1805,
        outcome=None,
        battle_type=None,
        is_defender=None,
        polity_key="unknown",
        commander_key="unknown",
        mnar=mnar,
    )


def _post(*, a_era: float = 10.0, tau_b: float = 0.7, sigma: float = 0.5) -> PosteriorSamples:
    n_eras = len(PRIORS.era_names)
    return PosteriorSamples(
        a_era=np.full((1, n_eras), a_era),
        beta_out=None,
        beta_type=None,
        beta_def=None,
        v_polity=None,
        c_cmd=None,
        tau_p=None,
        tau_c=None,
        tau_b=np.array([tau_b]),
        sigma=np.array([sigma]),
        n_chains=1,
        n_draws=1,
    )


def _outcome(
    design: ModelDesign,
    scores: ArrayLike,
    force: ArrayLike,
    *,
    c1: float = 0.5,
    c2: float = 1.6,
    beta_def: float = 0.0,
    sort_key: ArrayLike | None = None,
) -> OutcomeDraws:
    scores = np.atleast_2d(np.asarray(scores, dtype=float))
    force = np.asarray(force, dtype=float)
    t = scores.shape[0]
    return OutcomeDraws(
        design=design,
        side_scores=scores,
        force=force,
        beta_def=np.full(t, beta_def),
        c1=np.full(t, c1),
        c2=np.full(t, c2),
        sort_key=np.arange(t, dtype=float) if sort_key is None else np.asarray(sort_key),
    )


def _one_battle(
    a_outcome: str = "victory", b_outcome: str = "defeat"
) -> tuple[ModelDesign, ImputeDesign]:
    """A two-sided battle (sides 2 and 3), side 2 observed at 10.8, side 3 missing."""
    sides = battle(1, (1,), (2,), a_outcome=a_outcome, b_outcome=b_outcome)
    mdesign = build_model_design(sides)
    rows = [_row(2, 1), _row(3, 1)]
    lik = BattleLikelihood(1, (2,), np.array([10.8]), np.array([[4.0]]), "reconcile")
    idesign = build_impute_design(rows, [lik], PRIORS, "substantive")
    return mdesign, idesign


# --- exactness ---


def test_one_battle_accepted_draws_match_the_analytic_posterior_by_ks() -> None:
    mdesign, idesign = _one_battle("decisive_victory", "decisive_defeat")
    scores, slope, c1, c2 = np.array([0.3, -0.2]), 2.5, 0.5, 1.6
    outcome = _outcome(mdesign, scores, [slope], c1=c1, c2=c2)
    plan = build_smc_plan(idesign, mdesign, outcome, n_rounds=1, seed=0)
    block = idesign.battles[0]
    tau, sigma = 0.7, 0.5
    means = np.array([10.0, 10.0])
    mean, chol = battle_posterior(block, means, tau, sigma)

    rng = np.random.default_rng(11)
    stats = SmcStats.empty()
    d = np.array(
        [
            np.subtract(
                *draw_accepted(plan.battles[0], mean, chol, np.zeros(2), rng, outcome, 0, stats)
            )
            for _ in range(3000)
        ]
    )

    # Target of d = y_A - y_B: its conditional-Gaussian density times P(win | eta(d)).
    cov = np.linalg.inv(chol @ chol.T)
    m_d = mean[0] - mean[1]
    sd_d = float(np.sqrt(cov[0, 0] + cov[1, 1] - 2 * cov[0, 1]))
    grid = np.linspace(m_d - 9 * sd_d, m_d + 9 * sd_d, 20001)
    eta = scores[0] - scores[1] + slope * grid
    p_win = category_probs(eta, c1, c2)[:, 4]  # the recorded level, exact
    density = np.exp(-0.5 * ((grid - m_d) / sd_d) ** 2) * p_win
    cdf = np.cumsum(density)
    cdf /= cdf[-1]

    assert kstest(d, lambda x: np.interp(x, grid, cdf)).pvalue > 0.01
    # And it is not the proposal: the outcome moved the force difference.
    assert abs(d.mean() - m_d) > 0.15
    assert stats.cap_hits == 0
    assert stats.tries / stats.battle_rounds > 1.0


# --- structure of the substantive graph ---


def test_beta_out_is_absent_from_the_substantive_graph_and_present_in_covariate() -> None:
    rows = [_row(1, 1), _row(2, 1)]
    rows = [replace(rows[0], outcome="victory"), replace(rows[1], outcome="defeat")]
    lik = BattleLikelihood(1, (1,), np.array([10.0]), np.array([[4.0]]), "reconcile")
    covariate = build_impute_design(rows, [lik], PRIORS, "covariate")
    substantive = build_impute_design(rows, [lik], PRIORS, "substantive")

    assert covariate.outcome_active and not substantive.outcome_active
    assert "beta_out" in build_model(covariate).named_vars
    sub_model = build_model(substantive)
    assert "beta_out" not in sub_model.named_vars
    assert "outcome_level" not in sub_model.coords


def test_substantive_posterior_has_no_outcome_effect_in_side_means() -> None:
    from pipeline.imputers.conditional import side_means

    rows = [replace(_row(1, 1), outcome="victory"), replace(_row(2, 1), outcome="defeat")]
    design = build_impute_design(rows, [], PRIORS, "substantive")
    means = side_means(_post(), 0, design, np.random.default_rng(0))

    np.testing.assert_allclose(means, 10.0)


def test_unknown_conditioning_is_refused() -> None:
    with pytest.raises(ValueError, match="outcome_conditioning"):
        build_impute_design([_row(1, 1)], [], PRIORS, "other")
    with pytest.raises(ValueError, match="outcome_conditioning"):
        ImputeParams.from_params({"outcome_conditioning": "other"})
    assert ImputeParams.from_params({}).outcome_conditioning == "substantive"


# --- plan, streams and reproducibility ---


def _small_world_designs() -> tuple[SmcWorld, ImputeDesign]:
    """A simulated corpus plus an extra two-sided battle the model design does not have."""
    world = simulate_world(7, n_battles=60)
    extra = [_row(900_001, 900_001, mnar=True), _row(900_002, 900_001, mnar=True)]
    rows = world.side_rows + extra
    design = build_impute_design(rows, world.likelihoods, PRIORS, "substantive")
    return world, design


def _excluded_rows(design: ImputeDesign) -> np.ndarray:
    return np.flatnonzero(design.battle_ids == 900_001)


def test_battles_outside_the_model_design_take_the_covariate_draw() -> None:
    world, design = _small_world_designs()
    plan = build_smc_plan(design, world.model_design, world.outcome_draws(), n_rounds=6, seed=3)
    assert 900_001 not in {b.battle_id for b in plan.battles}
    assert len(plan.battles) == world.model_design.n_battles

    plain = draw_rounds(design, _post(), n_rounds=6, seed=3, mnar_delta=0.4)
    smc = draw_rounds(design, _post(), n_rounds=6, seed=3, mnar_delta=0.4, smc=plan)

    ex = _excluded_rows(design)
    np.testing.assert_array_equal(smc.values[:, ex], plain.values[:, ex])
    # The delta still lands on them (the extra battle's sides are imputed and mnar) ...
    assert np.isfinite(smc.values).all()
    # ... and the battles in the plan really were redrawn.
    covered = plan.covered_rows(design)
    assert not np.allclose(smc.values[:, covered], plain.values[:, covered])


def test_outcome_parameters_do_not_touch_the_covariate_stream() -> None:
    world, design = _small_world_designs()
    first = build_smc_plan(design, world.model_design, world.outcome_draws(), n_rounds=5, seed=9)
    other = build_smc_plan(
        design, world.model_design, world.outcome_draws(beta_force=0.2), n_rounds=5, seed=9
    )
    a = draw_rounds(design, _post(), n_rounds=5, seed=9, mnar_delta=0.0, smc=first)
    b = draw_rounds(design, _post(), n_rounds=5, seed=9, mnar_delta=0.0, smc=other)

    ex = _excluded_rows(design)
    np.testing.assert_array_equal(a.values[:, ex], b.values[:, ex])
    covered = first.covered_rows(design)
    assert not np.allclose(a.values[:, covered], b.values[:, covered])


def test_seeds_reproduce_and_differ() -> None:
    world, design = _small_world_designs()

    def run(seed: int) -> RoundSet:
        plan = build_smc_plan(
            design, world.model_design, world.outcome_draws(), n_rounds=4, seed=seed
        )
        return draw_rounds(design, _post(), n_rounds=4, seed=seed, mnar_delta=0.1, smc=plan)

    first, again, other = run(21), run(21), run(22)
    np.testing.assert_array_equal(first.values, again.values)
    assert not np.allclose(first.values, other.values)
    assert first.smc_stats is not None and first.smc_stats.battle_rounds == 4 * len(
        world.model_design.battle_ids
    )


def test_reconcile_theta_stream_differs_from_every_round_generator() -> None:
    # default_rng([seed, j]) is round j's generator; the old stream 1 equalled round 1's.
    n_rounds = 5_000
    assert n_rounds < THETA_STREAM
    assert THETA_STREAM not in {COVARIATE_STREAM, SMC_THETA_STREAM, SMC_ACCEPT_STREAM}
    theta_first = np.random.default_rng([7, THETA_STREAM]).random(8)
    for j in range(n_rounds):
        assert not np.array_equal(theta_first, np.random.default_rng([7, j]).random(8))


def test_theta_draw_per_round_is_stratified_on_its_own_stream() -> None:
    assert len({COVARIATE_STREAM, SMC_THETA_STREAM, SMC_ACCEPT_STREAM, 1}) == 4
    assert min(COVARIATE_STREAM, SMC_THETA_STREAM, SMC_ACCEPT_STREAM) > 100_000

    world, design = _small_world_designs()
    n_draws = 400
    key = np.random.default_rng(0).standard_normal(n_draws)
    outcome = _outcome(
        world.model_design,
        np.tile(world.scores, (n_draws, 1)),
        np.full(n_draws, 1.0),
        sort_key=key,
    )
    plan = build_smc_plan(design, world.model_design, outcome, n_rounds=20, seed=5)
    again = build_smc_plan(design, world.model_design, outcome, n_rounds=20, seed=5)
    other = build_smc_plan(design, world.model_design, outcome, n_rounds=20, seed=6)

    assert plan.theta_index == again.theta_index
    assert plan.theta_index != other.theta_index
    ranks = np.argsort(np.argsort(key))[list(plan.theta_index)]
    assert sorted(ranks // (n_draws // 20)) == list(range(20))  # one draw per stratum


def test_covariate_draws_are_reproducible_and_leave_round_streams_alone() -> None:
    world, design = _small_world_designs()
    one = covariate_draws(design, _post(), n_draws=8, seed=4)
    two = covariate_draws(design, _post(), n_draws=8, seed=4)
    np.testing.assert_array_equal(one, two)
    rounds = draw_rounds(design, _post(), n_rounds=8, seed=4, mnar_delta=0.0)
    assert not np.allclose(one, rounds.values)


# --- cap fallback ---


def test_cap_fallback_uses_sir_and_logs_the_battle_and_weight_entropy() -> None:
    # A wins decisively on scores alone: the recorded outcome is a decisive defeat, whose
    # probability sits at the floor for every proposal, so nothing is ever accepted.
    mdesign, idesign = _one_battle(a_outcome="decisive_defeat", b_outcome="decisive_victory")
    outcome = _outcome(mdesign, [40.0, -40.0], [0.0])
    plan = build_smc_plan(idesign, mdesign, outcome, n_rounds=1, seed=0)
    mean, chol = battle_posterior(idesign.battles[0], np.array([10.0, 10.0]), 0.7, 0.5)
    stats = SmcStats.empty()

    with structlog.testing.capture_logs() as logs:
        y = draw_accepted(
            plan.battles[0],
            mean,
            chol,
            np.zeros(2),
            np.random.default_rng(0),
            outcome,
            0,
            stats,
            max_tries=50,
            batch=16,
        )

    hits = [e for e in logs if e["event"] == "impute_smc_cap_hit"]
    assert len(hits) == 1 and hits[0]["battle_id"] == 1
    assert hits[0]["weight_entropy"] == pytest.approx(np.log(50), abs=1e-3)
    assert y.shape == (2,) and np.isfinite(y).all()
    assert stats.cap_hits == 1 and stats.tries == 50
    summary = stats.summary(1)
    assert summary["cap_hit_count"] == 1 and summary["cap_hit_battle_rate"] == 1.0


# --- MNAR delta ---


def test_mnar_delta_is_applied_before_acceptance() -> None:
    mdesign, _ = _one_battle()
    rows = [_row(2, 1), _row(3, 1, mnar=True)]
    lik = BattleLikelihood(1, (2,), np.array([10.8]), np.array([[4.0]]), "reconcile")
    design = build_impute_design(rows, [lik], PRIORS, "substantive")
    scores, slope, c1, c2, delta = np.array([0.0, 0.0]), 3.0, 0.5, 1.6, 2.0
    outcome = _outcome(mdesign, scores, [slope], c1=c1, c2=c2)
    plan = build_smc_plan(design, mdesign, outcome, n_rounds=2500, seed=1)

    rounds = draw_rounds(design, _post(), n_rounds=2500, seed=1, mnar_delta=delta, smc=plan)
    # Side 3 is imputed and mnar; its stored value carries the delta already, so the final
    # force difference is the accepted one. Acceptance saw d - delta, not d.
    d_final = rounds.values[:, 0] - rounds.values[:, 1]

    mean, chol = battle_posterior(design.battles[0], np.full(2, 10.0), TAU_B, SIGMA)
    cov = np.linalg.inv(chol @ chol.T)
    m_d = mean[0] - mean[1]
    sd_d = float(np.sqrt(cov[0, 0] + cov[1, 1] - 2 * cov[0, 1]))
    grid = np.linspace(m_d - 12 * sd_d, m_d + 12 * sd_d, 40001)
    p = category_probs(scores[0] - scores[1] + slope * grid, c1, c2)[:, 3]

    def expected(shift: float) -> float:
        w = np.exp(-0.5 * ((grid - shift - m_d) / sd_d) ** 2) * p
        return float((grid * w).sum() / w.sum())

    se = d_final.std() / np.sqrt(len(d_final))
    before = expected(-delta)  # proposals d - delta, accepted on d_final
    after = expected(0.0) - delta  # what a post-hoc shift would give
    assert d_final.mean() == pytest.approx(before, abs=4 * se)
    assert abs(after - before) > 10 * se


# --- label invariance ---


def test_acceptance_probability_is_invariant_to_swapping_the_side_labels() -> None:
    # The same battle twice: generals 1 and 2, general 1 the winner and the defender.
    # Orientation follows the lower side id, so only the ids differ between the two.
    sides_1 = [
        side(2, 1, (1,), outcome="victory", is_defender=True, battle_type="naval"),
        side(3, 1, (2,), outcome="defeat", is_defender=False, battle_type="naval"),
    ]
    sides_2 = [
        side(2, 1, (2,), outcome="defeat", is_defender=False, battle_type="naval"),
        side(3, 1, (1,), outcome="victory", is_defender=True, battle_type="naval"),
    ]
    params = DesignParams(defender_term=True, water_air_group=True)
    d1, d2 = (build_model_design(s, params) for s in (sides_1, sides_2))
    rows = [_row(2, 1), _row(3, 1)]
    idesign = build_impute_design(rows, [], PRIORS, "substantive")
    skill = {1: 0.7, 2: -0.4}
    force = np.array([1.1 + 0.5])  # land slope plus the water/air offset, water/air battle

    def draws(design: ModelDesign) -> OutcomeDraws:
        scores = np.zeros(design.n_sides)
        for s, g, w in zip(design.cmd_side, design.cmd_general, design.cmd_weight, strict=True):
            scores[s] += w * skill[int(design.general_ids[g])]
        return _outcome(design, scores, force, beta_def=0.45)

    rng = np.random.default_rng(2)
    y = rng.normal(10.0, 1.0, size=(200, 2))  # columns: side 2, side 3
    probs = []
    # General 1's army is side 2's in the first labelling and side 3's in the second.
    for design, armies in ((d1, y), (d2, y[:, ::-1])):
        plan = build_smc_plan(idesign, design, draws(design), n_rounds=1, seed=0)
        probs.append(acceptance_probability(plan.battles[0], armies, draws(design), 0))

    np.testing.assert_allclose(probs[0], probs[1], rtol=1e-12)
    assert probs[0].std() > 0.01  # the probability really depends on the troops


def test_water_air_battles_use_their_own_force_slope() -> None:
    mdesign, idesign = _one_battle()
    y = np.array([[11.0, 10.0]])
    land = _outcome(mdesign, [0.0, 0.0], [0.2])
    sea = _outcome(mdesign, [0.0, 0.0], [1.4])
    plan = build_smc_plan(idesign, mdesign, land, n_rounds=1, seed=0)
    p_land = acceptance_probability(plan.battles[0], y, land, 0)
    p_sea = acceptance_probability(plan.battles[0], y, sea, 0)

    assert p_sea[0] > p_land[0]  # a victory is likelier at a steeper slope when A is larger


# --- design hash and the model stage's refusal ---


def test_structural_hash_ignores_camp_weights_but_not_structure() -> None:
    def sides(log_a: float) -> list[SideInput]:
        return [
            side(1, 1, (1,), outcome="victory", log_troops=log_a),
            side(2, 1, (2,), outcome="victory", log_troops=9.0),
            side(3, 1, (3,), outcome="defeat", log_troops=10.0),
            *battle(2, (1,), (4,)),
        ]

    a = build_model_design(sides(9.5))
    b = build_model_design(sides(7.0))
    assert not np.allclose(a.cmd_weight, b.cmd_weight)  # camp credit moved with the troops
    assert structural_hash(a) == structural_hash(b)

    fewer = build_model_design(battle(2, (1,), (4,)))
    other_generals = build_model_design(battle(2, (1,), (5,)))
    assert structural_hash(a) != structural_hash(fewer)
    assert structural_hash(fewer) != structural_hash(other_generals)


def test_model_stage_refuses_substantive_rounds_from_another_design(tmp_path: Path) -> None:
    world = simulate_world(3, n_battles=30)
    design = world.model_design
    impute = world.impute_design("substantive")
    values = np.full((2, impute.n_sides), 9.0)
    rounds = RoundSet(values=values, is_imputed=~impute.is_observed, draw_index=(0, 0))
    good = structural_hash(design)
    write_rounds(
        tmp_path,
        scale="neutral",
        rounds=rounds,
        design=impute,
        run_id=5,
        seed=1,
        reconcile_run_id=2,
        config_digest="x",
        smc_design_hash=good,
    )

    read = read_rounds(tmp_path, "neutral")
    manifest = json.loads((tmp_path / "neutral" / "round_0" / "manifest.json").read_text())
    assert manifest["outcome_conditioning"] == "substantive" and manifest["design_hash"] == good
    assert all(r.outcome_conditioning == "substantive" and r.design_hash == good for r in read)
    check_round_design(read, good)
    with pytest.raises(ValueError, match="structural|design"):
        check_round_design(read, "0" * 32)


def test_covariate_rounds_pass_the_design_check_whatever_the_hash(tmp_path: Path) -> None:
    world = simulate_world(3, n_battles=30)
    impute = world.impute_design("covariate")
    rounds = RoundSet(
        values=np.full((1, impute.n_sides), 9.0), is_imputed=~impute.is_observed, draw_index=(0,)
    )
    write_rounds(
        tmp_path,
        scale="neutral",
        rounds=rounds,
        design=impute,
        run_id=5,
        seed=1,
        reconcile_run_id=2,
        config_digest="x",
    )
    read = read_rounds(tmp_path, "neutral")

    assert read[0].outcome_conditioning == "covariate" and read[0].design_hash is None
    check_round_design(read, "anything")


# --- moment matching and the measurement builder ---


def test_moment_matching_is_exact_per_draw_for_a_merged_camp() -> None:
    sides = [
        side(1, 1, (1,), outcome="victory", log_troops=9.0),
        side(2, 1, (2,), outcome="victory", log_troops=9.0),
        side(3, 1, (3,), outcome="defeat", log_troops=10.0),
    ]
    mdesign = build_model_design(sides)
    assert mdesign.side_members[0] == (1, 2)
    idesign = build_impute_design([_row(1, 1), _row(2, 1), _row(3, 1)], [], PRIORS)
    draws = np.random.default_rng(0).normal(9.5, 0.8, size=(300, 3))

    mu, sd = moment_match_x_diff(mdesign, idesign, draws)

    x_a = np.logaddexp(draws[:, 0], draws[:, 1])
    diff = x_a - draws[:, 2]
    assert mu[0] == pytest.approx(diff.mean())
    assert sd[0] == pytest.approx(diff.std(ddof=1))
    with pytest.raises(ValueError, match="two"):
        moment_match_x_diff(mdesign, idesign, draws[:1])


def test_moment_matching_floors_a_degenerate_sd() -> None:
    mdesign, idesign = _one_battle()
    draws = np.tile([10.0, 9.0], (5, 1))
    mu, sd = moment_match_x_diff(mdesign, idesign, draws)
    assert mu[0] == pytest.approx(1.0) and sd[0] == MIN_X_SD


def test_measurement_model_has_the_joint_graph_and_validates_input() -> None:
    mdesign, _ = _one_battle()
    model = build_measurement_model(mdesign, np.array([0.5]), np.array([1.2]), ModelPriors())
    for name in ("x_diff_latent", "z_x", "beta_force", "sigma_skill", "c1", "c2"):
        assert name in model.named_vars
    with pytest.raises(ValueError, match="positive"):
        build_measurement_model(mdesign, np.array([0.5]), np.array([0.0]), ModelPriors())
    with pytest.raises(ValueError, match="shape"):
        build_measurement_model(mdesign, np.zeros(2), np.ones(2), ModelPriors())


# --- recovery with a known theta ---

_RECOVERY_ROUNDS = 8


def test_substantive_recovers_beta_force_where_covariate_attenuates() -> None:
    """Known-theta version of the synthetic recovery check (the fitted one is marked model).

    Truth: beta_force 1.0 (naval +0.4), beta_def 0.5, sigma_skill 0.9, latent side, merged
    camps, about 35% of sides in two-sided battles missing at random. Skills, the defender
    term and cutpoints are held at the truth when estimating the slope, so the gap between
    modes is the imputation's. The forced-theta rows report how far the pooled slope
    follows a wrong beta in the outcome model.
    """
    world = simulate_world(1, n_battles=800)
    target = world.true_x_slope()

    cov_design = world.impute_design("covariate")
    covariate = world.pooled_force_slope(
        draw_rounds(
            cov_design,
            world.covariate_posterior(cov_design),
            n_rounds=_RECOVERY_ROUNDS,
            seed=5,
            mnar_delta=0.0,
        ).values
    ).mean()

    sub_design = world.impute_design("substantive")

    def substantive(beta: float | None) -> tuple[float, SmcStats]:
        plan = build_smc_plan(
            sub_design,
            world.model_design,
            world.outcome_draws(beta_force=beta),
            n_rounds=_RECOVERY_ROUNDS,
            seed=5,
        )
        rounds = draw_rounds(
            sub_design,
            world.covariate_posterior(sub_design),
            n_rounds=_RECOVERY_ROUNDS,
            seed=5,
            mnar_delta=0.0,
            smc=plan,
        )
        assert rounds.smc_stats is not None
        return float(world.pooled_force_slope(rounds.values).mean()), rounds.smc_stats

    # The observed-data joint estimate: the slope a theta fit settles on with impute's own
    # x prior (skills, defender term and cutpoints known). Printed, not gated.
    cov_mu, cov_sd = moment_match_x_diff(
        world.model_design,
        sub_design,
        covariate_draws(sub_design, world.covariate_posterior(sub_design), n_draws=400, seed=5),
    )
    joint_estimate = world.marginal_force_slope(cov_mu, cov_sd)

    at_truth, stats = substantive(None)
    low, _ = substantive(0.5)
    high, _ = substantive(1.5)
    print(
        f"\nrecovery: true-x slope {target:.3f}, covariate {covariate:.3f}, "
        f"substantive {at_truth:.3f}, theta 0.5 -> {low:.3f}, theta 1.5 -> {high:.3f}, "
        f"observed-data joint estimate (known skills) {joint_estimate:.3f}"
    )

    assert covariate < target - 0.15  # attenuated
    assert abs(at_truth - target) < 0.15  # recovered
    assert low < at_truth < high  # the pooled slope follows theta, partially
    assert (high - low) < 1.0  # the data pull it back: 1.0 apart in theta is less apart pooled
    assert stats.cap_hits == 0


# --- KS: an interval outcome and a merged camp ---


def _weighted_cdf(d_prop: np.ndarray, p: np.ndarray) -> Callable[[ArrayLike], np.ndarray]:
    """CDF of a proposal statistic reweighted by acceptance probability (the target)."""
    order = np.argsort(d_prop)
    cdf = np.cumsum(p[order])
    cdf /= cdf[-1]
    sorted_d = d_prop[order]
    return lambda x: np.interp(np.asarray(x, dtype=float), sorted_d, cdf)


def _ks_against_reweighted_proposals(
    mdesign: ModelDesign, idesign: ImputeDesign, outcome: OutcomeDraws, means: np.ndarray
) -> tuple[float, float]:
    """KS p-value of accepted ``x_A - x_B`` against the exact target, and mean shift."""
    plan = build_smc_plan(idesign, mdesign, outcome, n_rounds=1, seed=0)
    battle = plan.battles[0]
    mean, chol = battle_posterior(idesign.battles[0], means, 0.7, 0.5)
    n = len(mean)
    rng = np.random.default_rng(21)
    stats = SmcStats.empty()
    drawn = np.array(
        [
            draw_accepted(battle, mean, chol, np.zeros(n), rng, outcome, 0, stats)
            for _ in range(2500)
        ]
    )

    def diff(y: np.ndarray) -> np.ndarray:
        x_a = np.logaddexp.reduce(y[:, battle.members_a], axis=1)
        x_b = np.logaddexp.reduce(y[:, battle.members_b], axis=1)
        return np.asarray(x_a - x_b)

    cov = np.linalg.inv(chol @ chol.T)
    proposals = np.random.default_rng(22).multivariate_normal(mean, cov, size=400_000)
    p = acceptance_probability(battle, proposals, outcome, 0)
    d_prop = diff(proposals)
    p_value = float(kstest(diff(drawn), _weighted_cdf(d_prop, p)).pvalue)
    return p_value, float(abs(diff(drawn).mean() - d_prop.mean()))


def test_interval_outcome_accepted_draws_match_the_exact_target_by_ks() -> None:
    # Victory vs decisive defeat from the two sides' own words: A's level is in [3, 4].
    mdesign, idesign = _one_battle("victory", "decisive_defeat")
    assert (int(mdesign.k_lo[0]), int(mdesign.k_hi[0])) == (3, 4)
    outcome = _outcome(mdesign, [0.2, -0.1], [2.5], c1=0.5, c2=1.6)
    p_value, shift = _ks_against_reweighted_proposals(
        mdesign, idesign, outcome, np.array([10.0, 10.0])
    )
    assert p_value > 0.01
    assert shift > 0.1  # the interval still moved the force difference


def test_merged_camp_accepted_draws_match_the_exact_target_by_ks() -> None:
    sides = [
        side(1, 1, (1,), outcome="victory", log_troops=9.0),
        side(2, 1, (2,), outcome="victory", log_troops=9.0),
        side(3, 1, (3,), outcome="defeat", log_troops=10.0),
    ]
    mdesign = build_model_design(sides)
    assert mdesign.side_members[0] == (1, 2)
    rows = [_row(1, 1), _row(2, 1), _row(3, 1)]
    lik = BattleLikelihood(1, (1,), np.array([9.4]), np.array([[4.0]]), "reconcile")
    idesign = build_impute_design(rows, [lik], PRIORS, "substantive")
    outcome = _outcome(mdesign, np.zeros(mdesign.n_sides), [2.0], c1=0.5, c2=1.6)
    p_value, shift = _ks_against_reweighted_proposals(
        mdesign, idesign, outcome, np.array([9.5, 9.5, 10.0])
    )
    assert p_value > 0.01
    assert shift > 0.05


# --- M3: the MNAR delta reaches the theta-fit x prior ---


def test_covariate_draws_apply_the_mnar_delta_to_imputed_mnar_sides_only() -> None:
    _, design = _small_world_designs()
    plain = covariate_draws(design, _post(), n_draws=6, seed=4)
    shifted = covariate_draws(design, _post(), n_draws=6, seed=4, mnar_delta=0.7)
    moved = ~np.isclose(shifted, plain).all(axis=0)
    expected = ~design.is_observed & design.mnar
    assert expected.any()
    np.testing.assert_array_equal(moved, expected)
    np.testing.assert_allclose((shifted - plain)[:, expected], 0.7)


def test_moment_matched_prior_follows_the_mnar_delta_like_the_rounds_do() -> None:
    # Side 3 is imputed and MNAR: a delta of 0.8 moves the prior mean of x_A - x_B by -0.8,
    # which is what draw_rounds does to that side before acceptance.
    mdesign, _ = _one_battle()
    rows = [_row(2, 1), _row(3, 1, mnar=True)]
    lik = BattleLikelihood(1, (2,), np.array([10.8]), np.array([[4.0]]), "reconcile")
    design = build_impute_design(rows, [lik], PRIORS, "substantive")
    base = covariate_draws(design, _post(), n_draws=200, seed=2)
    moved = covariate_draws(design, _post(), n_draws=200, seed=2, mnar_delta=0.8)
    mu0, sd0 = moment_match_x_diff(mdesign, design, base)
    mu1, sd1 = moment_match_x_diff(mdesign, design, moved)
    assert mu1[0] - mu0[0] == pytest.approx(-0.8)
    assert sd1[0] == pytest.approx(sd0[0])


# --- M4: cross-validation on substantive rounds ---


def _round(conditioning: str) -> ImputedRound:
    return ImputedRound(0, 1, "neutral", {1: 9.0}, outcome_conditioning=conditioning)


def test_cv_refuses_substantive_rounds_unless_the_leak_is_allowed() -> None:
    with pytest.raises(ValueError, match="allow_cv_leak_substantive"):
        check_cv_leak([_round("covariate"), _round("substantive")], allow=False)
    with structlog.testing.capture_logs() as logs:
        assert check_cv_leak([_round("substantive")], allow=True) is True
    assert any(e["event"] == "evaluate_cv_leak_substantive" for e in logs)


def test_cv_on_covariate_rounds_is_not_leak_affected() -> None:
    assert check_cv_leak([_round("covariate")], allow=False) is False
    assert check_cv_leak([_round("covariate")], allow=True) is False


def test_evaluate_params_read_the_leak_flag() -> None:
    assert EvaluateParams.from_mapping({}).allow_cv_leak_substantive is False
    params = EvaluateParams.from_mapping({"allow_cv_leak_substantive": True})
    assert params.allow_cv_leak_substantive is True


# --- L5, L7: digests ---


def _write_with_digests(tmp_path: Path, outcome: str, params: str) -> list[ImputedRound]:
    world = simulate_world(3, n_battles=30)
    impute = world.impute_design("substantive")
    rounds = RoundSet(
        values=np.full((2, impute.n_sides), 9.0), is_imputed=~impute.is_observed, draw_index=(0, 0)
    )
    write_rounds(
        tmp_path,
        scale="neutral",
        rounds=rounds,
        design=impute,
        run_id=5,
        seed=1,
        reconcile_run_id=2,
        config_digest="x",
        smc_design_hash=structural_hash(world.model_design),
        smc_outcome_digest=outcome,
        smc_params_digest=params,
    )
    return read_rounds(tmp_path, "neutral")


def test_outcome_digest_tracks_bounds_and_force_group() -> None:
    design = simulate_world(3, n_battles=30).model_design
    assert outcome_digest(design) == outcome_digest(design)
    assert outcome_digest(replace(design, force_group=1 - design.force_group)) != outcome_digest(
        design
    )
    k_hi = design.k_hi.copy()
    k_hi[0] = k_hi[0] - 1 if k_hi[0] > 0 else k_hi[0] + 1
    assert outcome_digest(replace(design, k_hi=k_hi)) != outcome_digest(design)


def test_model_params_digest_tracks_priors_and_sampler_but_not_the_seed() -> None:
    base = load_model_params({})
    same = load_model_params({"sampler": {"random_seed": 1}})
    other_prior = load_model_params({"priors": {"skill_prior_sd": 3.1}})
    other_sampler = load_model_params({"sampler": {"draws": 321}})
    assert model_params_digest(base) == model_params_digest(same)
    assert model_params_digest(base) != model_params_digest(other_prior)
    assert model_params_digest(base) != model_params_digest(other_sampler)


def test_model_params_digest_ignores_cores_but_not_draws() -> None:
    base = load_model_params({})
    more_cores = load_model_params({"sampler": {"cores": base.sampler.cores + 3}})
    more_draws = load_model_params({"sampler": {"draws": base.sampler.draws + 1}})
    assert model_params_digest(base) == model_params_digest(more_cores)
    assert model_params_digest(base) != model_params_digest(more_draws)


def test_manifest_stores_digests_and_the_model_stage_warns_on_mismatch(tmp_path: Path) -> None:
    read = _write_with_digests(tmp_path, "o" * 32, "p" * 32)
    manifest = json.loads((tmp_path / "neutral" / "round_0" / "manifest.json").read_text())
    assert manifest["outcome_digest"] == "o" * 32 and manifest["params_digest"] == "p" * 32

    with structlog.testing.capture_logs() as logs:
        assert warn_round_digests(read, "o" * 32, "p" * 32) == []
    assert not [e for e in logs if e["log_level"] == "warning"]

    with structlog.testing.capture_logs() as logs:
        assert warn_round_digests(read, "x" * 32, "y" * 32) == ["outcome", "params"]
    events = {e["event"] for e in logs if e["log_level"] == "warning"}
    assert events == {
        "imputed_rounds_outcome_digest_mismatch",
        "imputed_rounds_params_digest_mismatch",
    }


def test_covariate_rounds_never_trigger_a_digest_warning() -> None:
    assert warn_round_digests([_round("covariate")], "o", "p") == []


# --- L6: the plan covers every model battle ---


def test_plan_refuses_a_model_battle_missing_from_the_impute_design() -> None:
    world = simulate_world(7, n_battles=60)
    dropped = int(world.model_design.battle_ids[3])
    keep = [r for r in world.side_rows if r.battle_id != dropped]
    keep_ids = {r.side_id for r in keep}
    liks = [lik for lik in world.likelihoods if set(lik.side_ids) <= keep_ids]
    design = build_impute_design(keep, liks, PRIORS, "substantive")
    with pytest.raises(ValueError, match="not in the impute design"):
        build_smc_plan(design, world.model_design, world.outcome_draws(), n_rounds=2, seed=1)


# --- M2: the wrong joint prior biases theta, impute's own prior does not ---


def test_a_plain_joint_x_prior_biases_the_theta_fit_and_the_impute_derived_prior_does_not() -> None:
    """Known skills, defender term and cutpoints; only the x prior behind theta varies.

    The world's true within-battle sigma is 0.5, not the comparator's 1.0, and every era
    has the same mean, so a battle with one measured side has a conditional mean for
    x_A - x_B that the plain prior (mean 0) throws away. Moment-matching impute's own
    covariate draws (H1 of handover-log 44, 18.11) recovers the slope the plain prior
    loses.
    """
    world = simulate_world(5, n_battles=800)
    design = world.impute_design("substantive")
    post = world.covariate_posterior(design)
    cov = covariate_draws(design, post, n_draws=400, seed=9)
    mu, sd = moment_match_x_diff(world.model_design, design, cov)

    truth = world.truth.beta_force
    impute_derived = world.marginal_force_slope(mu, sd)
    plain = world.marginal_force_slope(*world.plain_joint_prior(1.0))
    print(
        f"\nx prior behind theta: truth {truth}, impute-derived {impute_derived:.3f}, "
        f"plain sigma_w=1 {plain:.3f}"
    )

    assert abs(impute_derived - truth) < 0.15
    assert plain < truth - 0.2
    assert impute_derived - plain > 0.2


# --- the proposal is the covariate marginal the outcome-model fit used as its prior ---

_GROUPS = ("none", "one", "both")


def _random_effect_world(
    per_group: int,
) -> tuple[
    ModelDesign, ImputeDesign, PosteriorSamples, dict[str, list[int]], dict[str, np.ndarray]
]:
    """Commander effects dominate sigma (tau_c ~0.7 against sigma ~0.3), most commanders unseen.

    Battles come in three groups by how many sides are measured: none (both commanders
    unseen), one (side A measured, so its commander is seen; B unseen) and both. A seen
    commander's effect is the posterior draw's ``cA`` (A side) or ``cB`` (B side), the
    same for every battle, so one exact computation per group covers the whole group.
    """
    n_draws = 6
    rng = np.random.default_rng(5)
    draw = {
        "a": 10.0 + 0.1 * rng.standard_normal(n_draws),
        "tau_c": rng.uniform(0.6, 0.8, n_draws),
        "sigma": rng.uniform(0.25, 0.35, n_draws),
        "tau_b": rng.uniform(0.2, 0.4, n_draws),
        "cA": 0.5 + 0.2 * rng.standard_normal(n_draws),
        "cB": -0.3 + 0.2 * rng.standard_normal(n_draws),
    }
    sides: list[SideInput] = []
    rows: list[SideRow] = []
    likes: list[BattleLikelihood] = []
    battle_ids: dict[str, list[int]] = {g: [] for g in _GROUPS}
    measured_a = {"none": False, "one": True, "both": True}
    measured_b = {"none": False, "one": False, "both": True}
    bid = 0
    for g in _GROUPS:
        for _ in range(per_group):
            bid += 1
            battle_ids[g].append(bid)
            sides += battle(
                bid,
                (2 * bid,),
                (2 * bid + 1,),
                a_outcome="decisive_victory",
                b_outcome="decisive_defeat",
            )
            seen = {"A": measured_a[g], "B": measured_b[g]}
            for tag, sid in (("A", 2 * bid), ("B", 2 * bid + 1)):
                key = f"{tag}{bid}" if seen[tag] else f"u{tag}{bid}"
                rows.append(replace(_row(sid, bid), commander_key=key))
            ids = tuple(s for s, tag in ((2 * bid, "A"), (2 * bid + 1, "B")) if seen[tag])
            if ids:
                m = np.array([10.9, 9.7][: len(ids)])
                likes.append(BattleLikelihood(bid, ids, m, 4.0 * np.eye(len(ids)), "reconcile"))
    mdesign = build_model_design(sides)
    idesign = build_impute_design(rows, likes, PRIORS, "substantive")
    sampled = idesign.commander.sampled
    c_cmd = np.stack([draw["cA"] if k.startswith("A") else draw["cB"] for k in sampled], axis=1)
    post = PosteriorSamples(
        a_era=np.tile(draw["a"][:, None], (1, len(PRIORS.era_names))),
        beta_out=None, beta_type=None, beta_def=None, v_polity=None,
        c_cmd=c_cmd, tau_p=None, tau_c=draw["tau_c"], tau_b=draw["tau_b"], sigma=draw["sigma"],
        n_chains=1, n_draws=n_draws,
    )  # fmt: skip
    return mdesign, idesign, post, battle_ids, draw


def _exact_x_diff(
    g: str, draw: dict[str, np.ndarray], outcome: OutcomeDraws
) -> tuple[float, float]:
    """E[x_A - x_B | outcome, measurements, theta] by importance weighting on the marginal prior.

    The prior is the covariate model's marginal over the posterior draws (independent of
    the code under test), the weights are the measurement likelihood times
    ``P(decisive victory | eta)``.
    """
    rng = np.random.default_rng(99)
    n = 600_000
    f = rng.integers(0, len(draw["a"]), n)
    effect = {
        "A": draw["cA"][f] if g != "none" else draw["tau_c"][f] * rng.standard_normal(n),
        "B": draw["cB"][f] if g == "both" else draw["tau_c"][f] * rng.standard_normal(n),
    }
    u = draw["tau_b"][f] * rng.standard_normal(n)
    y = {t: draw["a"][f] + effect[t] + u + draw["sigma"][f] * rng.standard_normal(n) for t in "AB"}
    w = category_probs(
        outcome.side_scores[0, 0]
        - outcome.side_scores[0, 1]
        + float(np.ravel(outcome.force)[0]) * (y["A"] - y["B"]),
        float(outcome.c1[0]),
        float(outcome.c2[0]),
    )[:, 4]
    if g != "none":
        w = w * np.exp(-0.5 * 4.0 * (y["A"] - 10.9) ** 2)
    if g == "both":
        w = w * np.exp(-0.5 * 4.0 * (y["B"] - 9.7) ** 2)
    w = w / w.sum()
    d = y["A"] - y["B"]
    mean = float((w * d).sum())
    var = float((w * (d - mean) ** 2).sum())
    return mean, float(np.sqrt(var / (1.0 / np.sum(w**2))))


def _round_group_means(n_rounds: int = 40, per_group: int = 40) -> dict[str, tuple[float, ...]]:
    """Per group: simulated mean x_diff, its se, the exact mean and its se."""
    mdesign, idesign, post, battle_ids, draw = _random_effect_world(per_group)
    scores = np.zeros(mdesign.n_sides)
    outcome = _outcome(mdesign, scores, np.full(mdesign.n_battles, 2.0), c1=0.5, c2=1.6)
    plan = build_smc_plan(idesign, mdesign, outcome, n_rounds=n_rounds, seed=21)
    assert len(plan.battles) == 3 * per_group
    rounds = draw_rounds(idesign, post, n_rounds=n_rounds, seed=21, mnar_delta=0.0, smc=plan)
    row_of_side = {int(s): i for i, s in enumerate(idesign.side_ids)}
    out: dict[str, tuple[float, ...]] = {}
    for g in _GROUPS:
        ra = [row_of_side[2 * b] for b in battle_ids[g]]
        rb = [row_of_side[2 * b + 1] for b in battle_ids[g]]
        d = (rounds.values[:, ra] - rounds.values[:, rb]).ravel()
        exact, exact_se = _exact_x_diff(g, draw, outcome)
        out[g] = (float(d.mean()), float(d.std(ddof=1) / np.sqrt(d.size)), exact, exact_se)
    return out


def test_round_force_difference_matches_the_exact_posterior_when_random_effects_dominate() -> None:
    # Regression: proposing from one posterior draw's means fixed the unseen commanders'
    # effects before acceptance, so acceptance acted on about 20% of the x_diff variance
    # the outcome fit's prior has and the outcome moved x_diff about a fifth as far.
    for g, (sim, sim_se, exact, exact_se) in _round_group_means().items():
        tol = 4.0 * float(np.hypot(sim_se, exact_se))
        assert abs(sim - exact) < tol, f"{g}: rounds {sim:.3f} vs exact {exact:.3f} (tol {tol:.3f})"


def test_covariate_mode_rounds_are_the_plain_conditional_draws() -> None:
    from pipeline.imputers.conditional import (
        conditional_draw,
        round_context,
        select_draw_indices,
    )

    world, design = _small_world_designs()
    post = _post()
    rounds = draw_rounds(design, post, n_rounds=3, seed=4, mnar_delta=0.0)
    for j, flat in enumerate(select_draw_indices(post.n_chains, post.n_draws, 3)):
        rng = np.random.default_rng([4, j])
        ctx = round_context(design, post, flat, rng, None, None)
        expected = conditional_draw(design, ctx.means, ctx.tau_b, ctx.sigma, rng, None)
        np.testing.assert_array_equal(rounds.values[j], expected)


def test_theta_summary_reports_finite_mean_and_sd_without_touching_draws() -> None:
    design = simulate_world(3, n_battles=30).model_design
    rng = np.random.default_rng(0)
    t = 40
    draws = PosteriorDraws(
        skills=rng.normal(size=(t, 4)),
        side_scores=rng.normal(size=(t, 6)),
        beta_force=rng.normal(0.5, 0.1, size=t),
        beta_def=rng.normal(0.2, 0.05, size=t),
        c1=np.full(t, 0.5),
        c2=np.full(t, 1.5),
        sigma_skill=np.abs(rng.normal(1.0, 0.1, size=t)),
    )
    before = draws.beta_force.copy()

    out = theta_summary(draws, defender_term_used=design.defender_term_used)

    assert out["n_draws"] == t and isinstance(out["defender_term_used"], bool)
    for key in ("beta_force", "sigma_skill", "beta_def"):
        assert set(out[key]) == {"mean", "sd"} and all(np.isfinite(v) for v in out[key].values())
    assert out["beta_force"]["mean"] == pytest.approx(before.mean())
    np.testing.assert_array_equal(draws.beta_force, before)
