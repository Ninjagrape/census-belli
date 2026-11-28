"""Compile-once sampling draws exactly what pm.sample(nuts_sampler="nutpie") draws.

Real (small) NUTS runs, no database.
"""

from __future__ import annotations

import dataclasses
from collections.abc import Callable
from dataclasses import replace
from types import SimpleNamespace
from typing import Any

import numpy as np
import pytest
from structlog.testing import capture_logs

from pipeline.modelers.design import build_design, x_difference
from pipeline.modelers.model import (
    build_joint_latent_model,
    build_measurement_model,
    build_model,
)
from pipeline.modelers.priors import ModelPriors
from pipeline.modelers.records import ModelDesign
from pipeline.reconcilers import compiled_sampler
from pipeline.reconcilers.compiled_sampler import structure_key
from pipeline.reconcilers.model import SamplerSettings, sample
from tests.model.model_sim import simulate_tournament
from tests.unit.test_modelers_parity import _awkward_sides

SETTINGS = SamplerSettings(draws=60, tune=60, chains=2, cores=1, target_accept=0.9)
FAST = SamplerSettings(draws=25, tune=25, chains=2, cores=1, target_accept=0.9, random_seed=7)


@pytest.fixture(scope="module")
def design_and_x() -> tuple[ModelDesign, np.ndarray]:
    tour = simulate_tournament(11, generals_per_era=8, battles_per_era=40)
    design = build_design(tour.sides)
    return design, x_difference(design, tour.log_troops)


def _assert_same(a: Any, b: Any) -> None:
    assert set(a.posterior.data_vars) == set(b.posterior.data_vars)
    for name in a.posterior.data_vars:
        assert np.array_equal(a.posterior[name].values, b.posterior[name].values), name
    assert set(a.groups()) == set(b.groups())
    for name in a.constant_data.data_vars:
        assert np.array_equal(a.constant_data[name].values, b.constant_data[name].values), name


def test_swap_and_fresh_compile_match_pm_sample(
    design_and_x: tuple[ModelDesign, np.ndarray],
) -> None:
    design, x_diff = design_and_x
    priors = ModelPriors()
    key = structure_key("t", design, priors)
    compiled_sampler.clear_cache()
    x_other = x_diff + np.linspace(-0.5, 0.5, x_diff.size)
    for seed in (101, 202):
        settings = replace(SETTINGS, random_seed=seed)
        for x in (x_diff, x_other):  # first call compiles, second swaps data
            model = build_model(design, x, priors)
            reference = sample(model, settings)
            via_seam = sample(build_model(design, x, priors), settings, compile_key=key)
            _assert_same(reference, via_seam)
    # a swapped run must differ from the other data, or the swap proved nothing
    a = sample(build_model(design, x_diff, priors), SETTINGS, compile_key=key)
    b = sample(build_model(design, x_other, priors), SETTINGS, compile_key=key)
    assert not np.array_equal(a.posterior["beta_force"].values, b.posterior["beta_force"].values)
    assert len(compiled_sampler._CACHE) == 1  # noqa: SLF001 - one compile served every call


def test_no_warmup_group(design_and_x: tuple[ModelDesign, np.ndarray]) -> None:
    design, x_diff = design_and_x
    idata = sample(build_model(design, x_diff, ModelPriors()), SETTINGS)
    assert not any(g.startswith("warmup") for g in idata.groups())


def test_structure_key_tracks_content(design_and_x: tuple[ModelDesign, np.ndarray]) -> None:
    design, _ = design_and_x
    assert structure_key(design, ModelPriors()) == structure_key(design, ModelPriors())
    assert structure_key(design, ModelPriors()) != structure_key(
        design, replace(ModelPriors(), skill_prior_sd=9.0)
    )


def test_round_convergence_reuse_matches_independent_diagnostics(
    design_and_x: tuple[ModelDesign, np.ndarray],
) -> None:
    """The reference pass reads the gated rhat/ESS; values equal a fresh per-variable run."""
    import arviz as az  # noqa: PLC0415

    from pipeline.imputers.summarise import convergence  # noqa: PLC0415
    from pipeline.modelers.pool import round_convergence  # noqa: PLC0415

    design, x_diff = design_and_x
    idata = sample(build_model(design, x_diff, ModelPriors()), SETTINGS)
    got = round_convergence(idata)

    post = idata.posterior
    centred = post["skill"] - post["skill"].mean("general")
    with_centred = post.assign(skill_centred=centred)
    gated = convergence(
        az.InferenceData(posterior=with_centred.drop_vars("skill"), sample_stats=idata.sample_stats)
    )
    assert {k: got[k] for k in gated} == gated
    for name, value in got["reference"].items():
        rhat = np.asarray(az.rhat(with_centred[[name]])[name].values, dtype=float)
        ess = np.asarray(az.ess(with_centred[[name]], method="bulk")[name].values, dtype=float)
        assert value["max_rhat"] == float(np.nanmax(rhat))
        assert value["min_ess_bulk"] == float(np.nanmin(ess))


def test_mu_side_mcse_is_reused_and_equal() -> None:
    import arviz as az  # noqa: PLC0415

    from pipeline.reconcilers import summarise  # noqa: PLC0415

    rng = np.random.default_rng(3)
    idata = az.from_dict(
        posterior={"mu_side": rng.normal(size=(4, 200, 5))}, dims={"mu_side": ["side"]}
    )
    expected = {
        q: np.asarray(
            az.mcse(idata, var_names=["mu_side"], method="quantile", prob=q)["mu_side"].values
        )
        for q in (0.025, 0.5, 0.975)
    }
    calls = []
    real = az.mcse

    def counting(*args: Any, **kwargs: Any) -> Any:
        calls.append(kwargs["prob"])
        return real(*args, **kwargs)

    az.mcse = counting
    try:
        for q in (0.025, 0.975, 0.025, 0.5, 0.975, 0.025):
            assert np.array_equal(summarise._mu_side_quantile_mcse(idata, q), expected[q])
    finally:
        az.mcse = real
    assert sorted(calls) == [0.025, 0.5, 0.975]  # each quantile computed once


def test_fit_pooled_reduce_false_keeps_draws_and_gate_inputs(
    design_and_x: tuple[ModelDesign, np.ndarray],
) -> None:
    from pipeline.evaluators.fit import fit_pooled  # noqa: PLC0415
    from pipeline.modelers.config import ModelParams  # noqa: PLC0415

    design, x_diff = design_and_x
    mp = ModelParams.from_mapping(
        {
            "pooling": {"draws_kept_per_round": 10},
            "write": {"max_rhat": 9.0, "min_ess_bulk": 1.0, "max_divergences": 10_000},
            "sampler": {"draws": 60, "tune": 60, "chains": 2, "cores": 1},
        }
    )
    full = fit_pooled(design, [x_diff], mp, seed=5, label="a")
    lean = fit_pooled(design, [x_diff], mp, seed=5, label="b", reduce=False)
    assert lean.worst == full.worst
    assert lean.converged == full.converged
    assert lean.pooled is None and lean.rounds[0].reduction is None
    assert lean.rounds[0].draws is not None and full.rounds[0].draws is not None
    assert np.array_equal(lean.rounds[0].draws.skills, full.rounds[0].draws.skills)


def test_store_batches_rows_in_original_order() -> None:
    from datetime import UTC, datetime  # noqa: PLC0415
    from types import SimpleNamespace  # noqa: PLC0415

    from pipeline.reconcilers.records import SideEstimate  # noqa: PLC0415
    from pipeline.reconcilers.store import write_side_estimates  # noqa: PLC0415

    def est(side_id: int, quantity: Any) -> SideEstimate:
        return SideEstimate(
            side_id=side_id,
            quantity=quantity,
            value=1.0,
            lo=0.5,
            hi=2.0,
            run_id=3,
            n_reports=1,
            n_sources=1,
            method="m",
            updated_at=datetime(2026, 1, 1, tzinfo=UTC),
        )

    sent: list[tuple[str, list[int]]] = []

    class Conn:
        def execute(self, statement: object, params: object) -> SimpleNamespace:
            if isinstance(params, list):
                sent.append((str(statement), [p["side_id"] for p in params]))
            return SimpleNamespace(rowcount=0)

    rows = [est(1, "troops"), est(2, "troops"), est(3, "casualties"), est(4, "troops")]
    assert write_side_estimates(Conn(), rows) == 4
    assert [ids for _, ids in sent if ids] == [[1, 2], [3], [4]]


def _marked_design() -> ModelDesign:
    """Latent sides, a defender term and two force groups (as the parity test builds it)."""
    sides, _ = _awkward_sides()
    rng = np.random.default_rng(3)
    flag_of: dict[int, bool] = {}
    type_of: dict[int, str] = {}
    marked = []
    for s in sorted(sides, key=lambda s: s.side_id):
        type_of.setdefault(s.battle_id, "naval" if rng.random() < 0.3 else "field")
        flag = flag_of.setdefault(s.battle_id, True)
        flag_of[s.battle_id] = not flag
        marked.append(replace(s, is_defender=flag, battle_type=type_of[s.battle_id]))
    return build_design(marked)


def _measured(design: ModelDesign) -> tuple[np.ndarray, np.ndarray]:
    mean = np.full(design.n_sides, 9.5)
    sd = np.full(design.n_sides, 0.4)
    mean[::3] = sd[::3] = np.nan
    return mean, sd


def _joint_case() -> tuple[ModelDesign, Callable[[int], Any]]:
    sides, _ = _awkward_sides()
    design = build_design(sides)
    mean, sd = _measured(design)
    ramp = np.linspace(0.0, 1.0, design.n_sides)  # a uniform shift would cancel in x_A - x_B

    def build(variant: int) -> Any:
        # variant 1 moves each measured mean differently, so data_x_mu differs
        return build_joint_latent_model(design, mean + variant * ramp, sd, 1.0, ModelPriors())

    return design, build


def _measurement_case() -> tuple[ModelDesign, Callable[[int], Any]]:
    sides, _ = _awkward_sides()
    design = build_design(sides)
    base = np.linspace(-0.5, 0.5, design.n_battles)

    def build(variant: int) -> Any:
        sd = np.full(design.n_battles, 0.5 + 0.2 * variant)
        return build_measurement_model(design, base + 0.4 * variant, sd, ModelPriors())

    return design, build


def _weight_case() -> tuple[ModelDesign, Callable[[int], Any]]:
    sides, log_troops = _awkward_sides()
    design = build_design(sides)
    x = x_difference(design, log_troops)

    def build(variant: int) -> Any:
        # the CV path: same graph, a different mask in data_loglik_weight
        weight = np.ones(design.n_battles)
        weight[variant::4] = 0.0
        return build_model(design, x, ModelPriors(), loglik_weight=weight)

    return design, build


def _latent_defender_groups_case() -> tuple[ModelDesign, Callable[[int], Any]]:
    design = _marked_design()
    assert design.defender_term_used
    assert design.n_force_groups == 2
    mean, sd = _measured(design)
    ramp = np.linspace(0.0, 1.0, design.n_sides)  # a uniform shift would cancel in x_A - x_B

    def build(variant: int) -> Any:
        return build_joint_latent_model(design, mean + variant * ramp, sd, 1.0, ModelPriors())

    return design, build


@pytest.mark.parametrize(
    "case",
    [_joint_case, _measurement_case, _weight_case, _latent_defender_groups_case],
    ids=["joint_latent", "measurement", "loglik_weight", "latent_defender_two_groups"],
)
def test_cached_swap_is_bit_identical_to_pm_sample(
    case: Callable[[], tuple[ModelDesign, Callable[[int], Any]]],
) -> None:
    design, build = case()
    key = structure_key("t", design, ModelPriors())
    compiled_sampler.clear_cache()
    sample(build(0), FAST, compile_key=key)  # compiles
    assert len(compiled_sampler._CACHE) == 1  # noqa: SLF001
    swapped = sample(build(1), FAST, compile_key=key)  # reuses, swaps data
    assert len(compiled_sampler._CACHE) == 1  # noqa: SLF001 - no recompile
    reference = sample(build(1), FAST)
    assert set(swapped.posterior.data_vars) == set(reference.posterior.data_vars)
    for name in reference.posterior.data_vars:
        assert np.array_equal(swapped.posterior[name].values, reference.posterior[name].values), (
            name
        )
    other = sample(
        build(0), FAST, compile_key=key
    )  # swap back; the swap must matter, or the check proved nothing
    assert any(
        not np.array_equal(swapped.posterior[n].values, other.posterior[n].values)
        for n in reference.posterior.data_vars
    )


def test_structure_key_differs_on_every_structural_input(
    design_and_x: tuple[ModelDesign, np.ndarray],
) -> None:
    design, _ = design_and_x
    priors = ModelPriors()
    base = structure_key(design, priors)
    flipped = replace(design, defender_term_used=not design.defender_term_used)
    assert structure_key(flipped, priors) != base
    assert structure_key(replace(design, n_force_groups=design.n_force_groups + 1), priors) != base
    for field in dataclasses.fields(design):
        value = getattr(design, field.name)
        if isinstance(value, np.ndarray) and value.size:
            if value.dtype.kind in "US":
                changed = np.char.add(value, "x")
            else:
                changed = value.copy()
                changed.flat[0] = changed.flat[0] + 1  # type: ignore[operator]
            changed_design = dataclasses.replace(design, **{field.name: changed})  # type: ignore[arg-type]
            assert structure_key(changed_design, priors) != base, field.name
    for field in dataclasses.fields(priors):
        bumped = replace(priors, **{field.name: getattr(priors, field.name) + 0.125})
        assert structure_key(design, bumped) != base, field.name


def test_structure_key_rejects_unsupported_parts_but_hashes_the_real_ones(
    design_and_x: tuple[ModelDesign, np.ndarray],
) -> None:
    design, _ = design_and_x
    assert structure_key("a", 1, 2.5, True, None, (1, "b"), [np.float64(1.0)], b"x")
    assert structure_key(design, ModelPriors())  # TypeError if any field is unsupported
    assert len({structure_key(1), structure_key(1.0), structure_key("1")}) == 3
    for bad in (object(), {"a": 1}, {1}, np.array([None, 1], dtype=object)):
        with pytest.raises(TypeError):
            structure_key(bad)


@dataclasses.dataclass(frozen=True)
class _SharedVar:
    name: str


def test_shared_names_reads_both_nutpie_layouts() -> None:
    keyed = SimpleNamespace(
        shared_var_keys={_SharedVar("a"): "k0", _SharedVar("b"): "k1"},
    )
    assert compiled_sampler._shared_names(keyed) == {"a", "b"}  # noqa: SLF001
    by_name = SimpleNamespace(shared_data={"a": 1, "b": 2})
    assert compiled_sampler._shared_names(by_name) == {"a", "b"}  # noqa: SLF001


def test_unknown_data_var_recompiles_and_warns(
    design_and_x: tuple[ModelDesign, np.ndarray],
) -> None:
    design, x_diff = design_and_x
    model = build_model(design, x_diff, ModelPriors())
    key = structure_key("t", design)
    compiled_sampler.clear_cache()
    stub = SimpleNamespace(shared_var_keys=[], with_data=lambda **_: pytest.fail("swapped"))
    signature = compiled_sampler._signature(model, key)  # noqa: SLF001
    compiled_sampler._CACHE[signature] = stub  # noqa: SLF001
    with capture_logs() as logs:
        compiled = compiled_sampler._compiled_for(model, key)  # noqa: SLF001
    assert compiled is not stub
    warned = {e["name"] for e in logs if e["event"] == "compiled_sampler_unknown_data_var"}
    assert warned == {v.name for v in model.data_vars}
    # the recompiled model replaces the stale entry
    assert compiled_sampler._CACHE[signature] is compiled  # noqa: SLF001
