"""Partial credit for a sole-listed superior (handover-log 44): design, model, WAR, variants."""

from __future__ import annotations

import math
from dataclasses import replace
from pathlib import Path

import numpy as np
import pytest
import yaml

from pipeline.evaluators.variants import (
    VariantSpec,
    apply_side_transform,
    designs_equivalent,
    parse_variants,
)
from pipeline.modelers.aggregation import AggregationConfig, entry_weights
from pipeline.modelers.checks import prior_predictive
from pipeline.modelers.design import build_design, x_difference
from pipeline.modelers.model import assemble_side_scores, build_model
from pipeline.modelers.ordinal import expected_score, linear_predictor, log_likelihood
from pipeline.modelers.priors import ModelPriors
from pipeline.modelers.records import (
    KIND_NAMED,
    KIND_UNKNOWN,
    CommanderInput,
    DesignParams,
    SideInput,
)
from pipeline.modelers.war import DEFAULT_REPLACEMENT_PERCENTILE, compute_war
from tests.unit.modelers_helpers import battle, side

W = 0.25


def _superior_battle(weight: float = 0.9) -> list[SideInput]:
    """General 11 sole-listed as a superior on A; B is an ordinary named side."""
    return [
        side(1, 1, (11,), method="superior_partial", weights=(weight,)),
        side(2, 1, (21,), outcome="defeat"),
    ]


def test_superior_side_is_named_with_w_sup_and_a_subordinate_remainder() -> None:
    design = build_design(_superior_battle(weight=0.9))
    # The stored 0.9 is ignored: the design uses design_params.superior_weight.
    assert design.side_kind.tolist() == [KIND_NAMED, KIND_NAMED]
    assert design.cmd_weight[design.cmd_side == 0].tolist() == pytest.approx([W])
    assert design.side_subordinate_share.tolist() == pytest.approx([1 - W, 0.0])
    assert design.side_unknown_share.tolist() == [0.0, 0.0]
    assert design.cmd_method[design.cmd_side == 0].tolist() == ["superior_partial"]
    assert design.counts.max_weight_deviation == 0.0
    assert design.latent_sides.tolist() == [0]


def test_a_zero_weight_superior_row_is_still_detected_by_method() -> None:
    design = build_design(_superior_battle(weight=0.0))
    assert design.side_kind[0] == KIND_NAMED
    assert design.cmd_weight[design.cmd_side == 0].tolist() == pytest.approx([W])


def test_superior_weight_comes_from_design_params() -> None:
    design = build_design(_superior_battle(), DesignParams(superior_weight=0.5))
    assert design.cmd_weight[design.cmd_side == 0].tolist() == pytest.approx([0.5])
    assert design.side_subordinate_share[0] == pytest.approx(0.5)


def test_zero_superior_weight_gives_a_latent_side_on_mu_subordinate() -> None:
    design = build_design(_superior_battle(), DesignParams(superior_weight=0.0))
    assert design.side_kind.tolist() == [KIND_UNKNOWN, KIND_NAMED]
    assert design.side_subordinate_share.tolist() == [1.0, 0.0]
    assert design.side_unknown_share.tolist() == [0.0, 0.0]
    assert not (design.cmd_side == 0).any()
    assert 11 not in design.general_ids.tolist()
    assert design.counts.sides_subordinate_latent == 1
    assert design.counts.sides_unknown == 0


def test_zero_weight_changes_the_battle_set_against_a_latent_opponent() -> None:
    sides = [
        side(1, 1, (11,), method="superior_partial", weights=(0.25,)),
        side(2, 1, (), outcome="defeat"),
        *battle(2, (31,), (32,)),
    ]
    assert build_design(sides).counts.battles_included == 2
    zero = build_design(sides, DesignParams(superior_weight=0.0))
    assert zero.counts.battles_included == 1
    assert zero.counts.battles_no_creditable_side == 1


def test_superior_only_counts_and_generals() -> None:
    sides = (
        _superior_battle()
        + battle(2, (11,), (22,))  # 11 also commands one battle outright
        + [
            side(5, 3, (13,), method="superior_partial", weights=(0.25,)),
            side(6, 3, (23,), outcome="defeat"),
        ]
    )
    counts = build_design(sides).counts
    assert counts.sides_superior_partial == 2
    # 13 is credited only through superior_partial; 11 also has a rule_single entry.
    assert counts.generals_superior_only == 1
    assert counts.as_dict()["sides_superior_partial"] == 2


def test_camp_member_latent_share_is_share_times_one_minus_w_sup() -> None:
    sides = [
        side(1, 1, (11,), method="superior_partial", weights=(0.25,), log_troops=math.log(100.0)),
        side(2, 1, (12,), outcome="victory", log_troops=math.log(100.0)),
        side(3, 1, (31,), outcome="defeat"),
    ]
    design = build_design(sides)
    camp_a = design.cmd_side == 0
    weights = dict(zip(design.cmd_general[camp_a].tolist(), design.cmd_weight[camp_a], strict=True))
    by_id = {int(g): weights[i] for i, g in enumerate(design.general_ids) if i in weights}
    assert by_id[11] == pytest.approx(0.5 * W)
    assert by_id[12] == pytest.approx(0.5)
    assert design.side_subordinate_share[0] == pytest.approx(0.5 * (1 - W))
    assert design.side_unknown_share[0] == 0.0
    total = design.cmd_weight[camp_a].sum() + design.latent_share[0]
    assert total == pytest.approx(1.0)


def test_unclear_sole_commander_is_converted_only_when_asked() -> None:
    unclear = CommanderInput(11, 1.0, "rule_single", sole_commander_verdict="unclear")
    directed = CommanderInput(12, 1.0, "rule_single", sole_commander_verdict="directed")
    sides = [
        SideInput(1, 1, 1800, "victory", None, (unclear,)),
        SideInput(2, 1, 1800, "defeat", None, (CommanderInput(21, 1.0, "rule_single"),)),
        SideInput(3, 2, 1800, "victory", None, (directed,)),
        SideInput(4, 2, 1800, "defeat", None, (CommanderInput(22, 1.0, "rule_single"),)),
    ]
    base = build_design(sides)
    assert base.counts.sides_superior_partial == 0
    too = build_design(sides, DesignParams(unclear_as_superior=True))
    assert too.counts.sides_superior_partial == 1
    a_side = int(np.flatnonzero(too.side_ids == 1)[0])
    assert too.cmd_weight[too.cmd_side == a_side].tolist() == pytest.approx([W])
    d_side = int(np.flatnonzero(too.side_ids == 3)[0])
    assert too.cmd_weight[too.cmd_side == d_side].tolist() == pytest.approx([1.0])
    assert not designs_equivalent(base, too)


def test_rule_single_half_touches_rule_single_never_superior_partial() -> None:
    sides = _superior_battle() + [
        SideInput(
            3, 2, 1800, "victory", None, (CommanderInput(12, 1.0, "rule_single", None, "unclear"),)
        ),
        side(4, 2, (22,), outcome="defeat", method="llm"),
    ]
    design = build_design(sides)
    cfg = AggregationConfig(method="none", rule_single_scale=0.5)
    weights = entry_weights(design, cfg)
    methods = design.cmd_method.tolist()
    for entry, method in enumerate(methods):
        expected = 0.5 if method == "rule_single" else 1.0
        assert weights[entry] == expected, method
    assert "superior_partial" in methods
    assert methods.count("rule_single") == 2  # the unclear sole commander and B's 21


def test_variants_are_registered_as_design_params_refits() -> None:
    specs = {
        s.name: s
        for s in parse_variants(
            [
                {"name": "superior_zero", "kind": "design_params", "description": "x"},
                {"name": "superior_half", "kind": "design_params", "description": "x"},
                {"name": "superior_unclear_too", "kind": "design_params", "description": "x"},
            ]
        )
    }
    assert specs["superior_zero"].options == {"superior_weight": 0.0}
    assert specs["superior_half"].options == {"superior_weight": 0.5}
    assert specs["superior_unclear_too"].options == {"unclear_as_superior": True}
    with pytest.raises(ValueError, match="superior_weight"):
        parse_variants(
            [
                {
                    "name": "superior_half",
                    "kind": "design_params",
                    "description": "x",
                    "superior_weight": 1.0,
                }
            ]
        )


def _scores(design, draws: int = 30):  # type: ignore[no-untyped-def]
    rng = np.random.default_rng(3)
    skills = rng.normal(size=(draws, design.n_generals))
    sigma = np.full(draws, 1.0)
    z = rng.normal(size=(draws, design.latent_sides.size))
    mu_sub = rng.normal(size=draws)
    scores = assemble_side_scores(design, skills, sigma, z, None, None, mu_sub)
    return skills, sigma, z, mu_sub, scores


def test_side_score_is_named_part_plus_subordinate_latent() -> None:
    design = build_design(_superior_battle())
    skills, sigma, z, mu_sub, scores = _scores(design)
    g = int(np.flatnonzero(design.general_ids == 11)[0])
    expected = W * skills[:, g] + (1 - W) * (mu_sub + sigma * z[:, 0])
    np.testing.assert_allclose(scores[:, 0], expected)


def test_xwar_contributions_sum_to_the_side_value_and_realised_to_luck_plus_xwar() -> None:
    sides = _superior_battle() + battle(2, (11, 12), (22,), method="rule_roles")
    design = build_design(sides)
    skills, _, _, _, scores = _scores(design)
    draws = skills.shape[0]
    war = compute_war(
        design,
        skills,
        scores,
        np.zeros(design.n_battles),
        np.full(draws, 0.5),
        np.zeros(draws),
        np.full(draws, 0.6),
        np.full(draws, 2.0),
    )
    sup_side = 0
    entry = design.cmd_side == sup_side
    np.testing.assert_allclose(war.xwar_entry[:, entry].sum(axis=1), war.xwar_side[:, sup_side])
    y = np.empty(design.n_sides)
    y[design.side_a] = design.y_a
    y[design.side_b] = 1.0 - design.y_a
    luck = y[sup_side] - war.e_model[:, sup_side]
    np.testing.assert_allclose(
        war.realised_entry[:, entry].sum(axis=1), W * luck + war.xwar_side[:, sup_side]
    )


def test_pymc_potential_matches_numpy_with_a_subordinate_share() -> None:
    sides = _superior_battle() + battle(2, (11,), (22,)) + battle(3, (31,), (32,))
    design = build_design(sides)
    x = np.linspace(-0.5, 0.5, design.n_battles)
    model = build_model(design, x, ModelPriors())
    assert "mu_subordinate" in model.named_vars
    assert "mu_unknown" not in model.named_vars
    potential = model.compile_fn(
        model.replace_rvs_by_values([model.potentials[0]])[0],
        inputs=model.value_vars,
        on_unused_input="ignore",
    )
    rng = np.random.default_rng(0)
    point = model.initial_point()
    for name in point:
        point[name] = rng.normal(size=point[name].shape) * 0.7
    sigma = np.exp(point["sigma_skill_log__"])
    scores = assemble_side_scores(
        design,
        (sigma * point["z_skill"])[None],
        np.array([sigma]),
        point["z_side"][None],
        None,
        None,
        np.array([point["mu_subordinate"]]),
    )[0]
    c1 = float(np.exp(point["log_c1"]))
    c2 = c1 + float(np.exp(point["log_gap"]))
    eta = linear_predictor(
        design.side_a, design.side_b, scores, x, design.defender_diff, point["beta_force"], 0.0
    )
    np.testing.assert_allclose(
        float(potential(point)), log_likelihood(eta, design.k_lo, design.k_hi, c1, c2), rtol=1e-8
    )


def test_prior_predictive_draws_mu_subordinate(monkeypatch: pytest.MonkeyPatch) -> None:
    from pipeline.modelers import checks

    design = build_design(_superior_battle() + battle(2, (11,), (22,)))
    seen: dict[str, object] = {}
    real = assemble_side_scores

    def spy(*args: object) -> np.ndarray:
        seen["args"] = args
        return real(*args)  # type: ignore[arg-type]

    monkeypatch.setattr(checks, "assemble_side_scores", spy)
    prior_predictive(design, np.zeros(design.n_battles), ModelPriors(), n_draws=50, n_pairs=20)
    args = seen["args"]
    assert isinstance(args, tuple)
    mu_sub = args[6]
    assert isinstance(mu_sub, np.ndarray) and mu_sub.shape == (50,)
    assert float(mu_sub.std()) > 0.0


def test_design_params_defaults_and_equivalence_include_the_subordinate_share() -> None:
    a = build_design(_superior_battle())
    b = build_design(_superior_battle(), DesignParams(superior_weight=0.5))
    assert designs_equivalent(a, a)
    assert not designs_equivalent(a, b)
    assert replace(DesignParams(), superior_weight=0.0).superior_weight == 0.0
    # x_difference still works on a design with a subordinate share.
    assert x_difference(a, {1: 0.0, 2: 0.0}).shape == (1,)


def test_camp_xwar_sums_to_side_value_and_matches_an_independent_replacement() -> None:
    sides = [
        side(1, 1, (11,), method="superior_partial", weights=(0.25,), log_troops=math.log(100.0)),
        side(2, 1, (12,), outcome="victory", log_troops=math.log(100.0)),
        side(3, 1, (31,), outcome="defeat"),
    ]
    design = build_design(sides)
    skills, _, _, _, scores = _scores(design)
    draws = skills.shape[0]
    c1, c2 = np.full(draws, 0.6), np.full(draws, 2.0)
    war = compute_war(
        design,
        skills,
        scores,
        np.zeros(design.n_battles),
        np.full(draws, 0.5),
        np.zeros(draws),
        c1,
        c2,
    )
    camp = 0
    entry = design.cmd_side == camp
    np.testing.assert_allclose(war.xwar_entry[:, entry].sum(axis=1), war.xwar_side[:, camp])

    # Independent E(S) - E(S_rep): swap only the named part for the replacement skill.
    s_rep = np.percentile(skills, DEFAULT_REPLACEMENT_PERCENTILE, axis=1)
    rep = scores[:, camp].copy()
    for general, weight in zip(design.cmd_general[entry], design.cmd_weight[entry], strict=True):
        rep -= weight * (skills[:, general] - s_rep)
    a_side = int(design.side_a[0]) == camp
    opponent = scores[:, int(design.side_b[0] if a_side else design.side_a[0])]
    sign = 1.0 if a_side else -1.0
    expected = expected_score(sign * (scores[:, camp] - opponent), c1, c2) - expected_score(
        sign * (rep - opponent), c1, c2
    )
    np.testing.assert_allclose(war.xwar_side[:, camp], expected)


def test_equal_attribution_leaves_superior_partial_rows_untouched() -> None:
    superior = side(1, 1, (11,), method="superior_partial", weights=(0.25,))
    mixed = replace(
        side(3, 2, (12, 13), method="rule_roles"),
        commanders=(
            CommanderInput(11, 0.25, "superior_partial"),
            CommanderInput(12, 0.5, "rule_roles"),
            CommanderInput(13, 0.5, "rule_roles"),
        ),
    )
    spec = VariantSpec("equal_attribution", "side_transform", "d", {})
    out, _ = apply_side_transform(spec, [superior, mixed])
    assert out[0].commanders == superior.commanders
    assert out[1].commanders[0] == mixed.commanders[0]
    assert [c.attribution_weight for c in out[1].commanders[1:]] == [0.5, 0.5]


def test_unclear_too_matches_a_manual_unclear_row() -> None:
    manual = CommanderInput(11, 1.0, "manual", sole_commander_verdict="unclear")
    sides = [
        SideInput(1, 1, 1800, "victory", None, (manual,)),
        SideInput(2, 1, 1800, "defeat", None, (CommanderInput(21, 1.0, "rule_single"),)),
    ]
    assert build_design(sides).counts.sides_superior_partial == 0
    too = build_design(sides, DesignParams(unclear_as_superior=True))
    assert too.counts.sides_superior_partial == 1


def test_superior_weight_is_the_same_in_classify_and_model_config() -> None:
    root = Path(__file__).resolve().parents[2]
    classify = yaml.safe_load((root / "agents" / "classify.yaml").read_text(encoding="utf-8"))
    model = yaml.safe_load((root / "config" / "model_default.yaml").read_text(encoding="utf-8"))
    assert classify["params"]["superior_weight"] == model["design"]["superior_weight"]
