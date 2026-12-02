"""Bound kinds in reconcile: the loader rule, the per-kind excess, the export and its round trip.

Posteriors are built by hand and models are only built (not sampled), so this
runs in seconds.
"""

from __future__ import annotations

from dataclasses import replace
from pathlib import Path
from typing import Any

import numpy as np
import pytest

from pipeline.imputers.likelihood import likelihoods_from_draws, load_neutral_draws
from pipeline.reconcilers.design import Design, build_design
from pipeline.reconcilers.likelihood_export import (
    BOUND_EXPORT_VERSION,
    LOADING_NAMES,
    bound_export,
)
from pipeline.reconcilers.load import bound_kind_of
from pipeline.reconcilers.neutral import (
    MAX_NEUTRAL_DRAWS,
    _thin,
    summarise_neutral,
    write_neutral_draws,
)
from pipeline.reconcilers.records import ReconcileCounts, Report
from pipeline.reconcilers.summarise import _pooled
from tests.unit.test_reconcile_neutral import SIGMA, _report

pytest.importorskip("pymc")

STATED_SIDE = 30
DERIVED_SIDE = 31
POINT_SIDE = 10
UP_TO_SIDE = 20


def _bound(
    report_id: int, side_id: int, battle_id: int, year: int, kind: str, *, floor: bool
) -> Report:
    base = _report(report_id, side_id, battle_id, "unlabelled", year=year)
    return replace(
        base,
        is_lower_bound=floor,
        is_upper_bound=not floor,
        bound_kind=kind,
        extracted_context="derived: partial sum of 3 figures" if kind == "derived_partial" else "",
    )


def _reports(
    *, up_to: bool, kinds: tuple[str, ...] = ("stated", "derived_partial")
) -> list[Report]:
    reports = [_report(2, POINT_SIDE, 1)]
    for i, kind in enumerate(kinds):
        side = (STATED_SIDE, DERIVED_SIDE)[i]
        reports.append(_bound(10 + i, side, 3 + i, -300 - 10 * i, kind, floor=True))
    if up_to:
        reports.append(_bound(20, UP_TO_SIDE, 1, 1850, "stated", floor=False))
        reports.append(_report(21, UP_TO_SIDE, 1))
    return reports


def _design(**kwargs: Any) -> Design:
    return build_design(_reports(**kwargs), quantity="troops", ancient_cutoff_year=500)


# ── the loader rule ────────────────────────────────────────────────────────────────


@pytest.mark.parametrize(
    ("context", "kind"),
    [
        ("More than 50,000", "stated"),
        ("", "stated"),
        (None, "stated"),
        ("derived: partial sum of 3 whole-side figures, lower bound", "derived_partial"),
        ("derived: closed sum of 2 whole-side figures", "derived_partial"),
        ("derived: sum of 3 component figures, a lower bound", "derived_partial"),
        ("  Derived: partial sum", "derived_partial"),
        ("source says derived: nothing", "stated"),
    ],
)
def test_a_bound_row_is_derived_partial_only_when_its_context_starts_with_derived(
    context: str | None, kind: str
) -> None:
    assert bound_kind_of(context) == kind


def test_report_rejects_an_unknown_bound_kind() -> None:
    with pytest.raises(ValueError, match="bound_kind"):
        replace(_report(1, 1, 1), bound_kind="bogus")


def test_the_design_counts_bound_rows_by_kind_and_indexes_them() -> None:
    counts = ReconcileCounts()
    reports = _reports(up_to=True)
    design = build_design(reports, quantity="troops", ancient_cutoff_year=500, counts=counts)

    assert counts.bound_stated == 2  # the stated floor and the "up to"
    assert counts.bound_derived_partial == 1
    assert design.lower_bound_kinds == ("stated", "derived_partial")
    index = design.bound_kind_index(design.censor_upper_at, design.lower_bound_kinds)
    sides = design.side_index[design.censor_upper_at]
    assert {design.side_ids[s]: int(k) for s, k in zip(sides, index, strict=True)} == {
        STATED_SIDE: 0,
        DERIVED_SIDE: 1,
    }


def test_a_kind_with_no_lower_bound_row_is_not_listed() -> None:
    design = _design(up_to=False, kinds=("derived_partial",))

    assert design.lower_bound_kinds == ("derived_partial",)
    assert design.coords()["bound_kind"] == ["derived_partial"]


# ── the model ──────────────────────────────────────────────────────────────────────


def _build(design: Design, **priors: Any) -> Any:
    from pipeline.reconcilers.model import InflationPrior, ModelPriors, build_model

    return build_model(design, priors=ModelPriors(**priors), inflation=InflationPrior())


def _free(model: Any) -> dict[str, tuple[int, ...]]:
    return {v.name: tuple(np.shape(model.initial_point()[v.name])) for v in model.free_RVs}


def test_two_kinds_give_two_lambda_lower_and_one_lambda_upper() -> None:
    model = _build(_design(up_to=True), bound_excess_by_kind=True)

    shapes = {
        name: tuple(np.shape(model.initial_point()[model[name].name + "_log__"]))
        for name in ("lambda_lower", "lambda_upper")
    }
    assert shapes == {"lambda_lower": (2,), "lambda_upper": ()}
    assert tuple(model.named_vars_to_dims["lambda_lower"]) == ("bound_kind",)
    assert list(model.coords["bound_kind"]) == ["stated", "derived_partial"]
    assert np.isfinite(model.compile_logp()(model.initial_point()))


def test_the_per_kind_model_has_a_finite_gradient() -> None:
    # A larger corpus than the toy fixture: pytensor's gradient of a one-row index
    # partition fails to broadcast, which has nothing to do with the kinds.
    from tests.unit.test_reconcile_model import _reports as corpus

    reports = [
        replace(
            r,
            is_upper_bound=i % 5 == 1,
            is_lower_bound=i % 5 == 2,
            bound_kind="derived_partial" if i % 2 else "stated",
        )
        for i, r in enumerate(corpus("troops"))
    ]
    design = build_design(reports, quantity="troops", ancient_cutoff_year=500)
    model = _build(design, bound_excess_by_kind=True)

    assert len(design.lower_bound_kinds) == 2
    assert np.isfinite(model.compile_dlogp()(model.initial_point())).all()


def test_a_kind_without_rows_gets_no_parameter() -> None:
    model = _build(_design(up_to=True, kinds=("derived_partial",)), bound_excess_by_kind=True)

    assert tuple(np.shape(model.initial_point()["lambda_lower_log__"])) == (1,)
    assert list(model.coords["bound_kind"]) == ["derived_partial"]


def test_no_upper_rows_builds_no_lambda_upper() -> None:
    model = _build(_design(up_to=False), bound_excess_by_kind=True)

    assert "lambda_upper" not in model.named_vars
    assert "obs_bound_upper" not in model.named_vars
    assert "lambda_lower" in model.named_vars


def test_per_kind_off_is_identical_to_the_single_lambda_whatever_the_kinds() -> None:
    # bound_excess_by_kind: false must reproduce today's model: one scalar lambda_lower,
    # and the row kinds must not matter. Compare against a design whose rows are all
    # "stated" at several points of the parameter space.
    mixed = _design(up_to=True)
    flat = replace(mixed, bound_kind=np.zeros(mixed.n_obs, dtype=int))
    model_mixed = _build(mixed, bound_excess_by_kind=False)
    model_flat = _build(flat)

    assert tuple(np.shape(model_mixed.initial_point()["lambda_lower_log__"])) == ()
    logp_mixed, logp_flat = model_mixed.compile_logp(), model_flat.compile_logp()
    rng = np.random.default_rng(5)
    base = model_mixed.initial_point()
    for _ in range(4):
        point = {k: v + 0.1 * rng.standard_normal(np.shape(v)) for k, v in base.items()}
        assert logp_mixed(point) == logp_flat(point)


def test_default_priors_keep_the_single_lambda_lower() -> None:
    from pipeline.reconcilers.model import ModelPriors

    assert ModelPriors().bound_excess_by_kind is False
    assert ModelPriors.from_params(
        {"bound_excess_by_kind": True}, quantity="troops"
    ).bound_excess_by_kind


# ── the export ─────────────────────────────────────────────────────────────────────


def _idata(design: Design, *, by_kind: bool, lower_columns: int | None = None) -> Any:
    import arviz as az

    chains, per_chain = 2, 500
    index = (np.arange(chains * per_chain, dtype=np.float64) / 500.0).reshape(chains, per_chain)
    regimes = design.coords()["regime"]
    g_regime = np.zeros((chains, per_chain, len(regimes)))
    g_regime[:, :, regimes.index("unlabelled")] = 2.0 * index
    kinds = list(design.lower_bound_kinds)
    n_cols = len(kinds) if lower_columns is None else lower_columns
    lower: np.ndarray = (
        0.05 + 0.2 * np.arange(1, n_cols + 1)[None, None, :] + 0.01 * index[:, :, None]
        if by_kind
        else 0.07 + 0.01 * index
    )
    posterior: dict[str, np.ndarray] = {
        "mu_side": np.repeat(index[:, :, None], design.n_sides, axis=2),
        "m0": 9.0 - 4.0 * index,
        "s0": np.full((chains, per_chain), 1.0),
        "g_regime": g_regime,
        "a_era": 3.0 * index,
        "offset_bar": 4.0 * index,
        "beta_source": np.zeros((chains, per_chain, design.n_sources)),
        "delta_level": np.zeros((chains, per_chain, len(design.levels))),
        "sigma_source": np.full((chains, per_chain, design.n_sources), SIGMA),
        "lambda_lower": lower,
    }
    if design.censor_lower_at.size:
        posterior["lambda_upper"] = 0.26 + 0.01 * index
    coords: dict[str, list[str]] = {
        "side": [str(s) for s in design.side_ids],
        "regime": regimes,
        "source_key": design.coords()["source_key"],
        "level": list(design.levels),
    }
    dims: dict[str, list[str]] = {
        "mu_side": ["side"],
        "g_regime": ["regime"],
        "beta_source": ["source_key"],
        "delta_level": ["level"],
        "sigma_source": ["source_key"],
    }
    if by_kind:
        coords["bound_kind"] = [f"k{i}" for i in range(n_cols)] if lower_columns else kinds
        dims["lambda_lower"] = ["bound_kind"]
    return az.from_dict(posterior=posterior, coords=coords, dims=dims)


def _summary(design: Design, *, by_kind: bool) -> Any:
    ids = {s: i for i, s in enumerate(design.side_ids)}
    return summarise_neutral(
        _idata(design, by_kind=by_kind), design, dict.fromkeys(ids, 1), run_id=5, ci_mass=0.95
    )


def test_export_writes_per_kind_excess_draws_and_the_row_kind(tmp_path: Path) -> None:
    design = _design(up_to=True)
    summary = _summary(design, by_kind=True)
    bounds = summary.likelihood.bounds
    n_draws = summary.draws.shape[0]

    assert bounds.nu_lower_draws.shape == (n_draws, 2)
    assert bounds.nu_upper_draws.shape == (n_draws,)
    assert bounds.kind_names == ("stated", "derived_partial")
    side_ids = np.asarray(design.side_ids)[bounds.side_pos]
    by_side = {
        int(s): int(k)
        for s, k, d in zip(side_ids, bounds.kind, bounds.direction, strict=True)
        if d > 0
    }
    assert by_side == {STATED_SIDE: 0, DERIVED_SIDE: 1}
    # Column order is the kind order: the derived column is the larger one in the fixture.
    assert (bounds.nu_lower_draws[:, 1] > bounds.nu_lower_draws[:, 0]).all()

    path = write_neutral_draws(
        summary, processed_root=tmp_path, run_id=5, database="d", started_at="t"
    )
    with np.load(path) as data:
        assert int(data["bnd_version"]) == BOUND_EXPORT_VERSION == 2
        assert data["bnd_nu_lower_draws"].shape == (n_draws, 2)
        assert data["bnd_kind"].shape == data["bnd_side_pos"].shape
        assert data["bnd_kind_names"].tolist() == ["stated", "derived_partial"]


def test_a_pooled_lambda_lower_exports_one_column() -> None:
    bounds = _summary(_design(up_to=True), by_kind=False).likelihood.bounds

    assert bounds.nu_lower_draws.shape[1] == 1
    assert bounds.kind_names == ("pooled",)
    assert not bounds.kind.any()


def test_zero_upper_rows_export_nan_upper_draws_and_impute_accepts_them(tmp_path: Path) -> None:
    design = _design(up_to=False)
    summary = _summary(design, by_kind=True)
    bounds = summary.likelihood.bounds
    assert np.isnan(bounds.nu_upper_draws).all()
    assert "lambda_upper" not in _idata(design, by_kind=True).posterior.data_vars

    path = write_neutral_draws(
        summary, processed_root=tmp_path, run_id=5, database="d", started_at="t"
    )
    liks, stats = likelihoods_from_draws(load_neutral_draws(path), set(design.side_ids))

    assert stats.bound is not None
    assert sorted(side for lik in liks if lik.bounds for side in lik.bounds.side_ids) == [
        STATED_SIDE,
        DERIVED_SIDE,
    ]


def test_the_export_refuses_draws_whose_first_axis_is_not_the_theta_draws() -> None:
    design = _design(up_to=True)
    idata = _idata(design, by_kind=True)

    def draw_mean(name: str) -> np.ndarray:
        return np.asarray(_pooled(idata, name).mean(axis=0, keepdims=True))

    def draw_thinned(name: str) -> np.ndarray:
        draws = _thin(_pooled(idata, name), MAX_NEUTRAL_DRAWS)
        return draws[:-1] if name == "lambda_lower" else draws

    theta = np.random.default_rng(0).normal(size=(draw_thinned("mu_side").shape[0], 3))

    with pytest.raises(ValueError, match=r"axis 0 must be the \d+ thinned draws"):
        bound_export(draw_mean, draw_thinned, design, theta, LOADING_NAMES, ())


def test_the_export_refuses_a_kind_axis_that_disagrees_with_the_design() -> None:
    design = _design(up_to=True)
    idata = _idata(design, by_kind=True, lower_columns=3)

    def draw_mean(name: str) -> np.ndarray:
        return np.asarray(_pooled(idata, name).mean(axis=0, keepdims=True))

    def draw_thinned(name: str) -> np.ndarray:
        return _thin(_pooled(idata, name), MAX_NEUTRAL_DRAWS)

    theta = np.zeros((draw_thinned("mu_side").shape[0], 3))

    with pytest.raises(ValueError, match="lower-bound kinds"):
        bound_export(draw_mean, draw_thinned, design, theta, LOADING_NAMES, ())


# ── the summary ────────────────────────────────────────────────────────────────────


def test_bound_excess_stats_report_each_kind_separately() -> None:
    from pipeline.reconcilers.model import ModelPriors
    from pipeline.reconcilers.summarise import _bound_excess_stats

    design = _design(up_to=True)
    idata = _idata(design, by_kind=True)
    # Two columns with different spreads: pooling them would blur both into one sd.
    rng = np.random.default_rng(1)
    values = np.abs(rng.normal(0.0, 0.5, size=(2, 500, 2))) * np.array([1.0, 0.1])
    idata.posterior["lambda_lower"].values[:] = values

    stats = _bound_excess_stats(idata, ModelPriors(bound_excess_prior_sd=0.5))

    assert set(stats) == {"upper", "lower:stated", "lower:derived_partial"}
    assert stats["lower:stated"]["sd"] > 5 * stats["lower:derived_partial"]["sd"]
    assert stats["lower:derived_partial"]["contraction"] > stats["lower:stated"]["contraction"]
