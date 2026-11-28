"""The dataset-level gates, on small hand-built inputs."""

from __future__ import annotations

import numpy as np
import pytest

from pipeline.modelers.checks import (
    circularity_check,
    exclusion_concentration,
    extreme_ratio_dependence,
    fmi_top_generals,
    implausible_career_span,
    outcome_level_support,
    own_minus_opponent,
    posterior_predictive_category_check,
    prior_predictive,
    prior_predictive_sensible,
    top_indices,
)
from pipeline.modelers.config import load_model_params
from pipeline.modelers.design import build_design
from pipeline.modelers.model import PosteriorDraws, assemble_side_scores
from pipeline.modelers.priors import ModelPriors
from pipeline.modelers.records import ModelCounts
from tests.unit.modelers_helpers import battle

IDS = np.arange(100, 160)


def test_top_indices_ties_by_id() -> None:
    assert top_indices(np.array([7, 3, 5]), np.array([1.0, 1.0, 0.0]), 2).tolist() == [1, 0]


def _circ(**overrides: object) -> object:
    rng = np.random.default_rng(0)
    skill = rng.normal(size=60)
    args: dict[str, object] = {
        "general_ids": IDS,
        "beta_main": 0.50,
        "beta_joint_mean": 0.52,
        "beta_joint_sd": 0.1,
        "skill_main": skill,
        "skill_joint": skill + rng.normal(0, 0.05, 60),
        "score_main": skill,
        "score_joint": skill,
        "battles_per_general": np.full(60, 5),
    }
    args.update(overrides)
    return circularity_check(**args)  # type: ignore[arg-type]


def test_circularity_passes_when_fits_agree() -> None:
    assert _circ().passed  # type: ignore[attr-defined]


def test_circularity_fails_on_slope_gap() -> None:
    assert not _circ(beta_main=0.9).passed  # type: ignore[attr-defined]


def test_circularity_zero_between_variance_keeps_the_joint_sd_limit() -> None:
    result = _circ(beta_main=0.5, beta_joint_mean=0.5 + 0.049)
    assert result.passed  # type: ignore[attr-defined]
    assert result.details["beta_force_limit"] == pytest.approx(0.05)  # type: ignore[attr-defined]
    assert not _circ(beta_main=0.5, beta_joint_mean=0.5 + 0.051).passed  # type: ignore[attr-defined]


def test_circularity_between_round_variance_widens_the_slope_limit() -> None:
    gap = 0.08  # fails on joint_sd 0.1 alone (limit 0.05)
    assert not _circ(beta_main=0.5, beta_joint_mean=0.5 + gap).passed  # type: ignore[attr-defined]
    result = _circ(beta_main=0.5, beta_joint_mean=0.5 + gap, beta_between_var=0.04, n_rounds=4)
    # limit = 0.5 * sqrt(0.01 + 0.01) = 0.0707
    assert result.details["beta_force_limit"] == pytest.approx(0.5 * np.sqrt(0.02))  # type: ignore[attr-defined]
    assert result.details["beta_force_between_var"] == 0.04  # type: ignore[attr-defined]
    assert result.details["n_rounds"] == 4  # type: ignore[attr-defined]
    assert "B/m 0.0100" in result.message  # type: ignore[attr-defined]
    # 0.08 > 0.0707, so still failing; a larger B/m rescues it
    assert not result.passed  # type: ignore[attr-defined]
    assert _circ(beta_main=0.5, beta_joint_mean=0.5 + gap, beta_between_var=0.16, n_rounds=4).passed  # type: ignore[attr-defined]


def test_circularity_reports_the_gap_in_monte_carlo_error_units() -> None:
    result = _circ(
        beta_main=0.5,
        beta_joint_mean=0.5 + 0.08,
        beta_between_var=0.04,
        n_rounds=4,
        beta_joint_mcse=0.12,
    )
    expected = 0.08 / np.sqrt(0.01 + 0.12**2)  # B/m = 0.01
    assert result.details["beta_force_gap_mc_units"] == pytest.approx(expected)  # type: ignore[attr-defined]
    assert f"{expected:.1f} units of sqrt(B/m + joint MCSE^2)" in result.message  # type: ignore[attr-defined]
    # The limit and pass rule are unchanged by the new field.
    assert result.details["beta_force_limit"] == pytest.approx(0.5 * np.sqrt(0.02))  # type: ignore[attr-defined]


def test_circularity_mc_units_is_none_without_a_joint_mcse() -> None:
    result = _circ(beta_between_var=0.04, n_rounds=4)
    assert result.details["beta_force_gap_mc_units"] is None  # type: ignore[attr-defined]
    assert "unavailable" in result.message  # type: ignore[attr-defined]


@pytest.mark.parametrize(
    "overrides",
    [{"n_rounds": 0}, {"beta_between_var": -0.1}],
)
def test_circularity_rejects_invalid_round_arguments(overrides: dict[str, object]) -> None:
    with pytest.raises(ValueError):
        _circ(**overrides)


def test_circularity_fails_on_uncorrelated_skills() -> None:
    noise = np.random.default_rng(5).normal(size=60)
    result = _circ(skill_joint=noise, score_joint=noise)
    assert not result.passed  # type: ignore[attr-defined]


def test_circularity_scales_overlap_requirement_for_few_generals() -> None:
    skill = np.arange(10.0)
    result = _circ(
        general_ids=IDS[:10],
        skill_main=skill,
        skill_joint=skill,
        score_main=skill,
        score_joint=skill,
        battles_per_general=np.full(10, 5),
    )
    assert result.passed  # type: ignore[attr-defined]
    assert result.details["top_overlap_required"] == 8.0  # type: ignore[attr-defined]


def test_extreme_ratio_flags_dependent_general() -> None:
    entry_general = np.array([0, 0, 1, 1])
    xwar = np.array([0.3, 0.1, 0.2, 0.2])
    ratio = np.array([-3.0, 0.0, -3.0, 1.0])
    result = extreme_ratio_dependence(
        general_ids=np.array([10, 11]),
        entry_general=entry_general,
        entry_xwar=xwar,
        entry_log_ratio=ratio,
        top_idx=np.array([0, 1]),
    )
    assert not result.passed
    assert [o["general_id"] for o in result.details["offenders"]] == [10.0]


def test_own_minus_opponent_signs() -> None:
    design = build_design(battle(1, (1,), (2,)))
    assert own_minus_opponent(design, np.array([1.5])).tolist() == [1.5, -1.5]


def test_exclusion_concentration() -> None:
    counts = ModelCounts(sides_multi_commander_all=10, sides_default_split_all=2)
    ids = np.array([1, 2])
    ok = exclusion_concentration(
        general_ids=ids,
        n_included=np.array([8, 6]),
        n_uncredited=np.array([1, 4]),
        top_idx=np.array([0, 1]),
        counts=counts,
    )
    assert ok.passed
    bad = exclusion_concentration(
        general_ids=ids,
        n_included=np.array([8, 2]),
        n_uncredited=np.array([1, 8]),
        top_idx=np.array([0, 1]),
        counts=counts,
    )
    assert not bad.passed
    assert bad.details["low_credit_generals"] == [2]
    heavy = exclusion_concentration(
        general_ids=ids,
        n_included=np.array([8, 6]),
        n_uncredited=np.array([1, 4]),
        top_idx=np.array([0, 1]),
        counts=ModelCounts(sides_multi_commander_all=10, sides_default_split_all=5),
    )
    assert not heavy.passed


def test_career_span_and_fmi_gates() -> None:
    spans = np.array([[1800.0, 1815.0, 15.0], [1700.0, 1790.0, 90.0], [np.nan] * 3])
    result = implausible_career_span(general_ids=np.array([1, 2, 3]), spans=spans)
    assert not result.passed
    assert result.details["generals"] == [{"general_id": 2, "span_years": 90.0}]
    fmi = fmi_top_generals(
        general_ids=np.array([1, 2]), fmi=np.array([0.1, 0.5]), top_idx=np.array([0, 1])
    )
    assert not fmi.passed
    assert fmi.details["high_fmi_generals"] == [2]


def _tournament_design() -> tuple[object, np.ndarray]:
    rng = np.random.default_rng(2)
    levels = ["decisive_defeat", "defeat", "indecisive", "victory", "decisive_victory"]
    sides = []
    for b in range(1, 121):
        a, c = rng.choice(10, 2, replace=False) + 1
        k = int(rng.integers(0, 5))
        sides += battle(b, (int(a),), (int(c),), a_outcome=levels[k], b_outcome=levels[4 - k])
    design = build_design(sides)
    return design, rng.normal(size=design.n_battles)


def test_prior_predictive_summaries_are_consistent() -> None:
    design, x = _tournament_design()
    pp = prior_predictive(design, x, ModelPriors(), n_draws=200, seed=1)  # type: ignore[arg-type]
    assert pp.category_freq.sum() == np.float64(pp.category_freq.sum())
    assert abs(pp.category_freq.sum() - 1.0) < 1e-9
    assert prior_predictive_sensible(pp).passed
    wide = prior_predictive(design, x, ModelPriors(skill_prior_sd=8.0), n_draws=200, seed=1)  # type: ignore[arg-type]
    assert not prior_predictive_sensible(wide).passed


def test_posterior_predictive_check_passes_for_the_generating_model() -> None:
    rng = np.random.default_rng(11)
    levels = ["decisive_defeat", "defeat", "indecisive", "victory", "decisive_victory"]
    skills_true = rng.normal(size=10)
    sides = []
    from pipeline.modelers.ordinal import category_probs

    for b in range(1, 801):
        a, c = rng.choice(10, 2, replace=False)
        probs = category_probs(skills_true[a] - skills_true[c], 0.6, 2.0)
        k = int(rng.choice(5, p=probs))
        sides += battle(b, (int(a) + 1,), (int(c) + 1,), a_outcome=levels[k], b_outcome=None)
    design = build_design(sides)
    skills = np.tile(skills_true[design.general_ids - 1], (50, 1))
    draws = PosteriorDraws(
        skills=skills,
        side_scores=assemble_side_scores(design, skills, np.ones(50), None, None, None),
        beta_force=np.zeros(50),
        beta_def=np.zeros(50),
        c1=np.full(50, 0.6),
        c2=np.full(50, 2.0),
        sigma_skill=np.ones(50),
    )
    # Five levels at 95% would reject a correct model about a fifth of the time.
    result = posterior_predictive_category_check(
        design, draws, np.zeros(design.n_battles), level=0.999, seed=1
    )
    assert result.passed, result.message
    # A model with the wrong cutpoints must fail.
    wrong = PosteriorDraws(**{**draws.__dict__, "c1": np.full(50, 2.5), "c2": np.full(50, 4.0)})
    assert not posterior_predictive_category_check(
        design, wrong, np.zeros(design.n_battles), level=0.999, seed=1
    ).passed


def _one_sided_design_and_draws(c2: float = 8.0) -> tuple[object, PosteriorDraws]:
    """Side A always wins an ordinary battle, or the battle is indecisive.

    Counts follow the model's own folded frequencies at equal skills, so only
    the orientation (A always on top) departs from the fitted model.
    """
    from pipeline.modelers.ordinal import category_probs

    c1, n = 0.5, 400
    probs = category_probs(0.0, c1, c2)
    n_indecisive = round(n * float(probs[2]))
    rows = []
    for b in range(1, n + 1):
        a_out, b_out = ("indecisive", "indecisive") if b <= n_indecisive else ("victory", "defeat")
        rows += battle(b, (2 * b,), (2 * b + 1,), a_outcome=a_out, b_outcome=b_out)
    design = build_design(rows)
    skills = np.zeros((50, design.n_generals))
    draws = PosteriorDraws(
        skills=skills,
        side_scores=assemble_side_scores(design, skills, np.ones(50), None, None, None),
        beta_force=np.zeros(50),
        beta_def=np.zeros(50),
        c1=np.full(50, c1),
        c2=np.full(50, c2),
        sigma_skill=np.ones(50),
    )
    return design, draws


def test_posterior_predictive_check_is_orientation_invariant() -> None:
    design, draws = _one_sided_design_and_draws()

    result = posterior_predictive_category_check(
        design,  # type: ignore[arg-type]
        draws,
        np.zeros(design.n_battles),  # type: ignore[attr-defined]
        level=0.999,
        seed=1,
    )

    assert result.passed, result.message
    assert list(result.details["observed"]) == ["decisive", "ordinary", "indecisive"]
    assert len(result.details["lower"]) == 3
    oriented = result.details["oriented"]
    assert oriented["observed"]["victory"] > 0.5 and oriented["observed"]["defeat"] == 0.0
    assert len(oriented["lower"]) == 5
    # The oriented view does see the one-sidedness, but it is reference only.
    assert not oriented["lower"][3] <= oriented["observed"]["victory"] <= oriented["upper"][3]
    share = result.details["side_a_win_share"]
    assert share["observed"] == 1.0 and share["predictive_interval"][1] < 0.7


def test_posterior_predictive_check_says_the_decisive_level_is_untested() -> None:
    design, draws = _one_sided_design_and_draws()

    result = posterior_predictive_category_check(
        design,  # type: ignore[arg-type]
        draws,
        np.zeros(design.n_battles),  # type: ignore[attr-defined]
        level=0.999,
        seed=1,
    )

    assert result.details["n_decisive_observed"] == 0
    assert "decisive level is untested" in result.message
    assert "prior" in result.message


def test_prior_predictive_deviation_is_zero_for_equal_skills() -> None:
    """At a zero gap the expected score is exactly 0.5, though P(win) is not."""
    design, x = _tournament_design()
    pp = prior_predictive(design, x, ModelPriors(skill_prior_sd=1e-6), n_draws=200, seed=1)  # type: ignore[arg-type]

    assert pp.median_abs_win_dev < 1e-3
    assert 0.3 < float(pp.win_prob_quantiles[2]) < 0.45  # P(win) = expit(-c1), information only


def _support_design(levels: list[tuple[str, str]]) -> object:
    rows = []
    for i, (a, b) in enumerate(levels, start=1):
        rows += battle(i, (2 * i,), (2 * i + 1,), a_outcome=a, b_outcome=b)
    return build_design(rows)


def test_outcome_level_support_empty_decisive_group_passes_as_prior_only() -> None:
    design = _support_design([("victory", "defeat")] * 60 + [("indecisive", "indecisive")] * 40)

    result = outcome_level_support(design)

    assert result.passed and result.severity == "error"
    assert result.details["counts"] == {"decisive": 0, "ordinary": 60, "indecisive": 40}
    assert result.details["prior_tail_groups"] == ["decisive"]
    assert "upper tail from the prior" in result.message and "c1" in result.message


def test_outcome_level_support_thin_group_fails() -> None:
    design = _support_design(
        [("victory", "defeat")] * 150 + [("decisive_victory", "decisive_defeat")]
    )

    result = outcome_level_support(design)

    assert not result.passed
    assert result.details["thin_groups"] == ["decisive"]
    assert result.details["counts"]["decisive"] == 1
    assert result.details["shares"]["decisive"] == pytest.approx(1 / 151)


def test_outcome_level_support_passes_when_every_group_is_above_the_share() -> None:
    design = _support_design(
        [("victory", "defeat")] * 50
        + [("decisive_victory", "decisive_defeat")] * 5
        + [("indecisive", "indecisive")] * 45
    )

    result = outcome_level_support(design)

    assert result.passed and not result.details["prior_tail_groups"]


def test_outcome_level_support_threshold_is_a_parameter_and_read_from_config() -> None:
    design = _support_design(
        [("victory", "defeat")] * 95 + [("decisive_victory", "decisive_defeat")] * 5
    )

    assert outcome_level_support(design, 0.01).passed
    assert not outcome_level_support(design, 0.10).passed
    assert load_model_params({}).gates.outcome_level_min_share == 0.01
    custom = load_model_params({"gates": {"outcome_level_min_share": 0.2}})
    assert custom.gates.outcome_level_min_share == 0.2


def test_outcome_level_support_censored_battle_counts_for_no_group() -> None:
    design = _support_design([("victory", "decisive_defeat")] + [("victory", "defeat")] * 99)
    assert (design.k_lo != design.k_hi).sum() == 1

    result = outcome_level_support(design)

    assert result.details["censored"] == 1
    assert result.details["counts"] == {"decisive": 0, "ordinary": 99, "indecisive": 0}
    assert result.details["n_battles"] == 100
