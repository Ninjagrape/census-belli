"""Density-weighted WAR aggregation: weights, totals, decomposition, variants (handover-log 43)."""

from __future__ import annotations

import dataclasses
from types import SimpleNamespace

import numpy as np
import pytest

from pipeline.evaluators import sensitivity as sens_module
from pipeline.evaluators.fit import RoundFit, repool
from pipeline.evaluators.variants import parse_variants
from pipeline.modelers.aggregation import (
    NO_WAR,
    AggregationConfig,
    aggregation_diagnostics,
    battle_density,
    battle_weight_map,
    entry_weights,
    general_war_pairs,
    lowest_weight_outside_densest,
    within_war_ranks,
)
from pipeline.modelers.components import components
from pipeline.modelers.config import ModelParams
from pipeline.modelers.design import build_design
from pipeline.modelers.model import PosteriorDraws, assemble_side_scores
from pipeline.modelers.pool import rubin
from pipeline.modelers.records import ModelDesign
from pipeline.modelers.summarise import (
    adjacent_order_probability,
    assert_decomposition,
    pool_reductions,
    reduce_draws,
    summarise_single,
)
from pipeline.modelers.war import compute_war
from pipeline.reporters.records import BattleDetail, PooledPairDraws
from pipeline.reporters.within_war import (
    NO_WAR_LABEL,
    build_within_war,
    component_ranks,
    ordinal,
)
from tests.unit.modelers_helpers import battle, side

K = 40
NONE = AggregationConfig(method="none")
CROWDED = AggregationConfig(density_ref=1.0, power=0.5, window_years=1)


def _crowded_design() -> ModelDesign:
    """Six battles in one year (d = 2 with w = 1), generals 1-4, two wars and one no-war battle."""
    sides = (
        battle(1, (1,), (2,), war_id=7)
        + battle(2, (2,), (3,), a_outcome="defeat", b_outcome="victory", war_id=7)
        + battle(3, (1,), (3,), a_outcome="indecisive", b_outcome="indecisive", war_id=8)
        + battle(4, (4,), (1,), war_id=8)
        + battle(5, (3,), (4,), war_id=None)
        + battle(6, (4,), (2,), war_id=7)
    )
    return build_design(sides)


def _draws(design: ModelDesign, seed: int) -> PosteriorDraws:
    rng = np.random.default_rng(seed)
    skills = rng.normal(0.0, 1.0, (K, design.n_generals))
    sigma = np.ones(K)
    return PosteriorDraws(
        skills=skills,
        side_scores=assemble_side_scores(design, skills, sigma, None, None, None),
        beta_force=rng.normal(0.5, 0.1, K),
        beta_def=np.zeros(K),
        c1=np.full(K, 0.5),
        c2=np.full(K, 2.0),
        sigma_skill=sigma,
    )


def _war_args(design: ModelDesign, seed: int = 1) -> dict[str, np.ndarray]:
    d = _draws(design, seed)
    return {
        "skills": d.skills,
        "side_scores": d.side_scores,
        "x_diff": np.linspace(-1, 1, design.n_battles),
        "beta_force": d.beta_force,
        "beta_def": d.beta_def,
        "c1": d.c1,
        "c2": d.c2,
    }


# ---- battle_density -------------------------------------------------------------------


def test_density_window_edges_are_inclusive_and_count_the_battle_itself() -> None:
    d = battle_density(np.array([1800.0, 1801.0, 1802.0, 1805.0]), 1)

    np.testing.assert_allclose(d, [2 / 3, 3 / 3, 2 / 3, 1 / 3])


def test_density_of_a_single_battle_is_one_over_the_window_width() -> None:
    assert battle_density(np.array([1800.0]), 1)[0] == pytest.approx(1 / 3)
    assert battle_density(np.array([1800.0]), 0)[0] == 1.0


def test_density_of_undated_battles_is_nan_and_they_count_for_nobody() -> None:
    d = battle_density(np.array([1800.0, np.nan, 1801.0]), 1)

    assert np.isnan(d[1])
    np.testing.assert_allclose(d[[0, 2]], [2 / 3, 2 / 3])
    assert np.isnan(battle_density(np.array([np.nan, np.nan]), 1)).all()


def test_density_handles_bc_years_and_rejects_fractions() -> None:
    d = battle_density(np.array([-331.0, -330.0, -200.0]), 1)

    np.testing.assert_allclose(d, [2 / 3, 2 / 3, 1 / 3])
    with pytest.raises(ValueError, match="whole numbers"):
        battle_density(np.array([1800.5]), 1)


# ---- aggregation_weights --------------------------------------------------------------


def test_weight_follows_the_formula_and_is_capped_at_one() -> None:
    design = _crowded_design()  # six battles in one year: d = 2

    w = entry_weights(design, CROWDED)
    assert np.allclose(w, np.sqrt(1.0 / 2.0))
    assert (entry_weights(design, AggregationConfig(density_ref=30.0)) == 1.0).all()


def test_power_zero_and_method_none_give_all_ones_and_undated_gives_one() -> None:
    design = _crowded_design()
    assert (entry_weights(design, AggregationConfig(density_ref=1.0, power=0.0)) == 1.0).all()
    assert (entry_weights(design, NONE) == 1.0).all()
    undated = build_design(battle(1, (1,), (2,), year=None) + battle(2, (2,), (3,), year=None))
    assert (entry_weights(undated, CROWDED) == 1.0).all()


def test_rule_single_half_halves_only_rule_single_entries() -> None:
    sides = battle(1, (1,), (2, 3), method="rule_single") + [
        side(4, 2, (1,), method="rule_single"),
        side(5, 2, (2, 3), outcome="defeat", method="rule_roles", weights=(0.7, 0.3)),
    ]
    design = build_design(sides)
    half = AggregationConfig(method="none", rule_single_scale=0.5)

    w = entry_weights(design, half)

    expected = np.where(design.cmd_method == "rule_single", 0.5, 1.0)
    np.testing.assert_array_equal(w, expected)
    assert 0.5 in w and 1.0 in w


def test_component_scope_counts_density_only_inside_the_general_component() -> None:
    # Two disjoint pairs fighting in the same year: global d = 2, component d = 2/3 (w=1).
    design = build_design(battle(1, (1,), (2,)) + battle(2, (3,), (4,)))
    comp = components(design).component_id
    cfg_g = AggregationConfig(density_ref=0.5, power=1.0, scope="global")
    cfg_c = dataclasses.replace(cfg_g, scope="component")

    assert np.allclose(entry_weights(design, cfg_g), 0.5 / (2 / 3))  # capped below
    assert np.allclose(entry_weights(design, cfg_c, component_id=comp), 1.0)
    with pytest.raises(ValueError, match="component"):
        entry_weights(design, cfg_c)


def test_refit_weights_equal_the_baseline_by_battle_id_and_one_when_absent() -> None:
    baseline = _crowded_design()
    base_w = entry_weights(baseline, CROWDED)
    by_battle = battle_weight_map(baseline, base_w)
    subset = build_design(
        battle(1, (1,), (2,)) + battle(5, (3,), (4,)) + battle(99, (1,), (4,), year=1900)
    )

    w = entry_weights(subset, CROWDED, battle_weights=by_battle)

    battle_of_entry = subset.cmd_side // 2
    for entry, b in enumerate(battle_of_entry):
        bid = int(subset.battle_ids[b])
        assert w[entry] == pytest.approx(by_battle.get(bid, 1.0))
    assert (w[subset.battle_ids[battle_of_entry] == 99] == 1.0).all()


def test_diagnostics_and_lowest_weight_outside_the_densest_component() -> None:
    design = build_design(
        battle(1, (1,), (2,))
        + battle(2, (2,), (1,))
        + battle(3, (1,), (2,))
        + battle(4, (3,), (4,), year=1700)
    )
    cfg = AggregationConfig(density_ref=0.5, power=1.0)
    w = entry_weights(design, cfg)

    diag = aggregation_diagnostics(design, cfg, w)
    low = lowest_weight_outside_densest(design, w, components(design).component_id)

    assert diag["n_undated"] == 0
    assert diag["density_scope"] == "global"
    assert diag["share_below_one"] == pytest.approx(0.75)
    assert diag["weight_min"] == pytest.approx(0.5)
    assert {r["general_id"] for r in low} == {3, 4}


# ---- config ---------------------------------------------------------------------------


@pytest.mark.parametrize(
    ("block", "message"),
    [
        ({"method": "bogus"}, "method"),
        ({"density_ref": 0}, "density_ref"),
        ({"density_ref": -3}, "density_ref"),
        ({"power": -0.1}, "power"),
        ({"window_years": -1}, "window_years"),
        ({"window_years": 1.5}, "window_years"),
        ({"scope": "region"}, "scope"),
        ({"rule_single_scale": 0}, "rule_single_scale"),
        ({"nonsense": 1}, "unknown"),
    ],
)
def test_config_validation_errors(block: dict[str, object], message: str) -> None:
    with pytest.raises(ValueError, match=message):
        ModelParams.from_mapping({"war_aggregation": block})


def test_default_config_reads_the_yaml_block() -> None:
    from pipeline.modelers.config import load_model_params

    mp = load_model_params({})

    assert (mp.aggregation.method, mp.aggregation.density_ref) == ("density", 30.0)
    assert (mp.aggregation.power, mp.aggregation.window_years, mp.aggregation.scope) == (
        0.5,
        1,
        "global",
    )


# ---- compute_war ----------------------------------------------------------------------


def test_compute_war_without_weights_is_bit_exact_with_the_plain_loop() -> None:
    design = _crowded_design()
    args = _war_args(design)

    war = compute_war(design, **args)

    ref_x = np.zeros((K, design.n_generals))
    ref_r = np.zeros((K, design.n_generals))
    for entry, general in enumerate(design.cmd_general):
        ref_x[:, general] += war.xwar_entry[:, entry]
        ref_r[:, general] += war.realised_entry[:, entry]
    assert np.array_equal(war.total_xwar, ref_x)
    assert np.array_equal(war.total_realised, ref_r)


def test_weighted_totals_equal_the_weighted_entry_sums_per_draw() -> None:
    design = _crowded_design()
    args = _war_args(design)
    weights = np.linspace(0.3, 1.0, design.cmd_side.shape[0])

    plain = compute_war(design, **args)
    weighted = compute_war(design, **args, entry_weight=weights)

    expected = np.zeros((K, design.n_generals))
    for entry, general in enumerate(design.cmd_general):
        expected[:, general] += weights[entry] * plain.xwar_entry[:, entry]
    np.testing.assert_allclose(weighted.total_xwar, expected)
    np.testing.assert_array_equal(weighted.xwar_entry, plain.xwar_entry)


# ---- reduce_draws, pooling, decomposition ---------------------------------------------


def _pooled(design: ModelDesign, cfg: AggregationConfig):  # type: ignore[no-untyped-def]
    x = np.linspace(-1, 1, design.n_battles)
    reductions = [reduce_draws(design, _draws(design, s), x, 40.0, cfg) for s in (1, 2)]
    return reductions, pool_reductions(design, reductions, "total_war")


def test_method_none_reproduces_the_unweighted_totals_exactly() -> None:
    design = _crowded_design()
    x = np.linspace(-1, 1, design.n_battles)
    draws = _draws(design, 1)

    reduced = reduce_draws(design, draws, x, 40.0, NONE)

    plain = compute_war(
        design,
        draws.skills,
        draws.side_scores,
        x,
        draws.force_slopes(design),
        draws.beta_def,
        draws.c1,
        draws.c2,
        40.0,
    )
    assert np.array_equal(reduced.total_xwar, plain.total_xwar)
    assert (reduced.entry_weight == 1.0).all()


def test_decomposition_passes_on_weighted_sums_and_fails_on_a_broken_weight() -> None:
    design = _crowded_design()
    _, pooled = _pooled(design, CROWDED)

    assert assert_decomposition(design, pooled) < 1e-9
    assert pooled.entry_weight is not None and (pooled.entry_weight < 1.0).all()
    broken = dataclasses.replace(pooled, entry_weight=pooled.entry_weight * 1.1)
    with pytest.raises(RuntimeError, match="weighted sum"):
        assert_decomposition(design, broken)
    unweighted = dataclasses.replace(pooled, entry_weight=None)
    with pytest.raises(RuntimeError):
        assert_decomposition(design, unweighted)


def test_war_sd_and_p_above_next_equal_those_from_weighted_entry_draws() -> None:
    design = _crowded_design()
    reductions, pooled = _pooled(design, CROWDED)
    weights = reductions[0].entry_weight
    assert weights is not None
    x = np.linspace(-1, 1, design.n_battles)
    by_round = []
    for seed in (1, 2):
        d = _draws(design, seed)
        war = compute_war(
            design, d.skills, d.side_scores, x, d.force_slopes(design), d.beta_def, d.c1, d.c2, 40.0
        )
        total = np.zeros((K, design.n_generals))
        for entry, general in enumerate(design.cmd_general):
            total[:, general] += weights[entry] * war.xwar_entry[:, entry]
        by_round.append(total)

    expected = rubin(by_round)

    np.testing.assert_allclose(pooled.war_sd, expected.sd)
    mixed = np.concatenate(by_round)
    np.testing.assert_allclose(
        pooled.p_above_next_rank,
        adjacent_order_probability(mixed, pooled.rank),
        equal_nan=True,
    )


def test_merged_camp_and_latent_opponent_still_decompose_with_weights_below_one() -> None:
    sides = [
        side(10, 1, (1,), outcome="victory", log_troops=9.0),
        side(11, 1, (2,), outcome="victory", log_troops=8.0),
        side(12, 1, (3,), outcome="defeat", log_troops=9.5),
        *battle(2, (), (1,)),
        *battle(3, (3,), (2,), a_outcome="defeat", b_outcome="victory"),
    ]
    design = build_design(sides)
    assert design.counts.camps_merged == 1 and design.latent_sides.size > 0
    skills = np.random.default_rng(3).normal(size=(K, design.n_generals))
    scores = assemble_side_scores(
        design,
        skills,
        np.ones(K),
        np.random.default_rng(4).normal(size=(K, design.latent_sides.size)),
        np.random.default_rng(5).normal(size=K),
        None,
    )
    draws = PosteriorDraws(
        skills=skills,
        side_scores=scores,
        beta_force=np.full(K, 0.5),
        beta_def=np.zeros(K),
        c1=np.full(K, 0.5),
        c2=np.full(K, 2.0),
        sigma_skill=np.ones(K),
    )

    reduced = reduce_draws(
        design, draws, np.zeros(design.n_battles), 40.0, AggregationConfig(density_ref=0.5)
    )
    fit = summarise_single(design, reduced, "total_war")

    assert reduced.entry_weight is not None and (reduced.entry_weight < 1.0).all()
    assert assert_decomposition(design, fit) < 1e-9


# ---- evaluate variants ----------------------------------------------------------------


def test_variants_parse_validate_their_options() -> None:
    specs = parse_variants(
        [
            {"name": "war_unweighted", "kind": "post_hoc", "description": "x"},
            {"name": "war_dref_low", "kind": "post_hoc", "description": "x"},
            {"name": "rule_single_half", "kind": "post_hoc", "description": "x"},
            {"name": "war_density_component", "kind": "post_hoc", "description": "x"},
        ]
    )

    assert [s.options.get("method") for s in specs][0] == "none"
    assert specs[1].options["density_ref"] == 20.0
    assert specs[2].options["rule_single_scale"] == 0.5
    assert specs[3].options["scope"] == "component"
    with pytest.raises(ValueError, match="density_ref"):
        parse_variants(
            [{"name": "war_dref_low", "kind": "post_hoc", "description": "x", "density_ref": -1}]
        )
    with pytest.raises(ValueError, match="unknown option"):
        parse_variants(
            [{"name": "war_dref_low", "kind": "post_hoc", "description": "x", "bogus": 1}]
        )


def _round_fits(design: ModelDesign) -> list[RoundFit]:
    x = np.linspace(-1, 1, design.n_battles)
    return [RoundFit(i, SimpleNamespace(), _draws(design, i + 1), None, x) for i in range(2)]  # type: ignore[arg-type]


def test_repool_with_only_the_aggregation_changed_gives_a_different_total() -> None:
    design = _crowded_design()
    rounds = _round_fits(design)

    weighted = repool(
        design, rounds, replacement_percentile=40.0, rank_by="total_war", war_aggregation=CROWDED
    )
    plain = repool(
        design, rounds, replacement_percentile=40.0, rank_by="total_war", war_aggregation=NONE
    )

    assert not np.allclose(weighted.war_mean, plain.war_mean)
    np.testing.assert_allclose(weighted.war_mean, np.sqrt(0.5) * plain.war_mean)


def test_post_hoc_runs_for_an_aggregation_only_change_and_skips_a_no_change() -> None:
    design = _crowded_design()
    mp = ModelParams.from_mapping(
        {
            "pooling": {"draws_kept_per_round": 10},
            "war_aggregation": {"density_ref": 1.0},
        }
    )
    inputs = SimpleNamespace(design=design, mp=mp)
    baseline = SimpleNamespace(rounds=_round_fits(design))
    unweighted = parse_variants(
        [{"name": "war_unweighted", "kind": "post_hoc", "description": ""}]
    )[0]
    same = parse_variants(
        [{"name": "war_dref_low", "kind": "post_hoc", "description": "", "density_ref": 1.0}]
    )[0]

    changed = sens_module._post_hoc(unweighted, inputs, baseline)  # type: ignore[arg-type]
    unchanged = sens_module._post_hoc(same, inputs, baseline)  # type: ignore[arg-type]

    assert changed is not None and unchanged is None
    base_fit = repool(
        design,
        baseline.rounds,
        replacement_percentile=40.0,
        rank_by="total_war",
        war_aggregation=mp.aggregation,
    )
    assert not np.allclose(changed.fit.war_mean, base_fit.war_mean)  # type: ignore[union-attr]


# ---- within-war pairs and ranks -------------------------------------------------------


def test_design_carries_war_ids_and_pairs_split_a_general_across_wars() -> None:
    design = _crowded_design()

    pair_general, pair_war, entry_pair = general_war_pairs(design)

    assert design.war_id.tolist() == [7, 7, 8, 8, NO_WAR, 7]
    general_1 = int(np.flatnonzero(design.general_ids == 1)[0])
    assert sorted(pair_war[pair_general == general_1].tolist()) == [7, 8]
    assert entry_pair.shape == design.cmd_side.shape


def test_pooled_within_war_means_equal_weighted_entry_sums() -> None:
    design = _crowded_design()
    _, pooled = _pooled(design, CROWDED)
    ww = pooled.within_war
    assert ww is not None and pooled.entry_weight is not None

    expected = np.zeros(ww.mean.shape[0])
    _, _, entry_pair = general_war_pairs(design)
    np.add.at(expected, entry_pair, pooled.entry_xwar * pooled.entry_weight)
    np.testing.assert_allclose(ww.mean, expected, atol=1e-9)
    # Summing a general's pair draws over wars gives their total draws.
    totals = np.zeros((ww.draws.shape[0], design.n_generals))
    for i, g in enumerate(ww.pair_general):
        totals[:, g] += ww.draws[:, i]
    np.testing.assert_allclose(totals.mean(axis=0), pooled.war_mean, atol=1e-9)


def test_rank_interval_on_a_clear_fixture() -> None:
    rng = np.random.default_rng(0)
    base = np.array([3.0, 2.0, 1.0])
    draws = base + rng.normal(0, 0.01, (200, 3))

    rank, size, lo, hi = within_war_ranks(np.array([5, 5, 5]), base, draws)

    assert rank.tolist() == [1, 2, 3] and size.tolist() == [3, 3, 3]
    assert lo.tolist() == hi.tolist() == [1.0, 2.0, 3.0]


# ---- report: within-war table ---------------------------------------------------------


def _detail(
    general: int, battle_id: int, war_id: int | None, war: float, weight: float, name: str = "W"
) -> BattleDetail:
    return BattleDetail(
        general_id=general,
        battle_id=battle_id,
        battle_name=f"B{battle_id}",
        year=1800,
        polity=None,
        side_outcome=None,
        command_role=None,
        attribution_weight=1.0,
        expected_war=war,
        expected_score_model=None,
        expected_score_replacement=None,
        actual_outcome=None,
        war_id=war_id,
        war_name=None if war_id is None else f"{name}{war_id}",
        aggregation_weight=weight,
    )


def _battles() -> dict[int, tuple[BattleDetail, ...]]:
    return {
        1: (  # two wars and a no-war battle
            _detail(1, 1, 3, 0.4, 0.5),
            _detail(1, 2, 3, 0.4, 0.5),
            _detail(1, 3, 4, 0.9, 1.0),
            _detail(1, 4, 4, 0.9, 1.0),
            _detail(1, 5, None, 5.0, 1.0),
        ),
        2: (_detail(2, 1, 3, 0.1, 0.5), _detail(2, 2, 3, 0.2, 0.5)),
        3: (_detail(3, 6, 4, 0.3, 1.0), _detail(3, 7, 4, 0.3, 1.0)),
    }


def test_within_war_rank_weights_totals_and_buckets_the_no_war_battle() -> None:
    tables = build_within_war(_battles(), {1: "A", 2: "B", 3: "C"}, min_battles=2)

    war3 = {r.general_id: r for r in tables.wars[3]}
    assert war3[1].total == pytest.approx(0.4)  # (0.4 + 0.4) * 0.5, not 0.8
    assert (war3[1].rank, war3[2].rank, war3[1].n_ranked) == (1, 2, 2)
    war4 = {r.general_id: r for r in tables.wars[4]}
    assert war4[1].total == pytest.approx(1.8) and war4[1].rank == 1
    assert [r.general_id for r in tables.no_war] == [1]
    assert tables.no_war[0].rank is None and tables.no_war[0].war_name == NO_WAR_LABEL
    assert all(r.war_id is not None for rows in tables.wars.values() for r in rows)


def test_min_battles_applies_to_the_within_war_denominator() -> None:
    battles = _battles()
    battles[4] = (_detail(4, 9, 3, 9.0, 1.0),)

    tables = build_within_war(battles, {}, min_battles=2)

    assert 4 not in {r.general_id for r in tables.wars[3]}
    assert tables.wars[3][0].n_ranked == 2


def test_primary_war_is_the_largest_weight_sum_with_ties_to_the_larger_war_wins() -> None:
    battles = _battles()
    tables = build_within_war(battles, {}, min_battles=2)
    # General 1: weight sums 1.0 (war 3) and 2.0 (war 4) -> war 4 despite nothing flattering.
    assert tables.primary[1].war_id == 4
    assert tables.primary[1].label.startswith("1st of ")

    tie = {
        1: (
            _detail(1, 1, 3, 0.1, 1.0),
            _detail(1, 2, 3, 0.1, 1.0),
            _detail(1, 3, 4, 0.5, 1.0),
            _detail(1, 4, 4, 0.5, 1.0),
        )
    }
    assert (
        build_within_war(tie, {}, min_battles=2).primary[1].war_id == 4
    )  # equal sum a, larger WAR


def test_rank_interval_comes_from_pooled_pair_draws_when_present() -> None:
    rng = np.random.default_rng(1)
    pairs = PooledPairDraws(
        {
            (1, 3): 0.4 + rng.normal(0, 0.001, 100),
            (2, 3): 0.15 + rng.normal(0, 0.001, 100),
            (1, 4): 1.8 + rng.normal(0, 0.001, 100),
            (3, 4): 0.6 + rng.normal(0, 0.001, 100),
        }
    )

    tables = build_within_war(_battles(), {}, min_battles=2, pair_draws=pairs)

    assert [(r.rank_lo, r.rank_hi) for r in tables.wars[3]] == [(1.0, 1.0), (2.0, 2.0)]
    no_draws = build_within_war(_battles(), {}, min_battles=2)
    assert all(r.rank_lo is None for rows in no_draws.wars.values() for r in rows)


def test_component_rank_and_ordinals() -> None:
    ranks = component_ranks({1: 3.0, 2: 5.0, 3: 1.0, 4: None}, {1: 0, 2: 0, 3: 1, 4: 1})

    assert ranks == {2: (1, 2), 1: (2, 2), 3: (1, 1)}
    assert [ordinal(n) for n in (1, 2, 3, 4, 11, 12, 13, 21, 112)] == [
        "1st",
        "2nd",
        "3rd",
        "4th",
        "11th",
        "12th",
        "13th",
        "21st",
        "112th",
    ]


def test_refit_variant_applies_rule_single_scale_once() -> None:
    baseline = build_design(
        battle(1, (1,), (2,), method="rule_single")
        + battle(2, (2,), (3,), method="rule_roles")
        + battle(3, (1,), (3,), method="rule_roles")
        + battle(4, (3,), (1,), method="rule_roles")
        # Battle 5 mixes a rule_single side and a rule_roles side.
        + [
            side(10, 5, (1,), method="rule_single"),
            side(11, 5, (2,), outcome="defeat", method="rule_roles"),
        ]
    )
    cfg = AggregationConfig(density_ref=1.0, power=0.5, window_years=1, rule_single_scale=0.5)
    mp = ModelParams.from_mapping({"war_aggregation": cfg.as_dict()})
    inputs = SimpleNamespace(design=baseline, mp=mp)
    by_battle = sens_module.SensitivityInputs.baseline_battle_weights(inputs)  # type: ignore[arg-type]
    density_only = entry_weights(baseline, dataclasses.replace(cfg, rule_single_scale=1.0))
    assert density_only.max() < 1.0
    variant = build_design(
        battle(1, (1,), (2,), method="rule_single")
        + [
            side(10, 5, (1,), method="rule_single"),
            side(11, 5, (2,), outcome="defeat", method="rule_roles"),
        ]
    )

    w = entry_weights(variant, cfg, battle_weights=by_battle)

    battle_of_entry = variant.cmd_side // 2
    for entry, method in enumerate(variant.cmd_method):
        bid = int(variant.battle_ids[battle_of_entry[entry]])
        d = by_battle[bid]
        expected = d * 0.5 if method == "rule_single" else d
        assert w[entry] == pytest.approx(expected)
    assert by_battle[5] == pytest.approx(float(density_only[_battle_entries(baseline, 5)][0]))
    assert (w[variant.cmd_method == "rule_single"] < w[variant.cmd_method == "rule_roles"]).all()


def _battle_entries(design: ModelDesign, battle_id: int) -> np.ndarray:
    b = int(np.flatnonzero(design.battle_ids == battle_id)[0])
    return np.flatnonzero(design.cmd_side // 2 == b)


def test_within_war_warns_once_naming_wars_without_pair_draws() -> None:
    from structlog.testing import capture_logs

    rng = np.random.default_rng(0)
    pairs = PooledPairDraws({(1, 4): 1.8 + rng.normal(0, 0.001, 100)})

    with capture_logs() as logs:
        build_within_war(_battles(), {}, min_battles=2, pair_draws=pairs)

    warned = [e for e in logs if e["event"] == "within_war_pair_draws_missing"]
    assert len(warned) == 1
    assert warned[0]["log_level"] == "warning"
    assert 3 in warned[0]["war_ids"]
