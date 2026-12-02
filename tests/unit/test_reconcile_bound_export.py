"""The bound rows reconcile's neutral fit exports for the impute stage.

Posteriors are built by hand; nothing samples.
"""

from __future__ import annotations

import math
from pathlib import Path

import numpy as np
import pytest

from pipeline.reconcilers.design import Design, build_design
from pipeline.reconcilers.likelihood_export import BOUND_EXPORT_VERSION
from pipeline.reconcilers.neutral import NeutralSummary, summarise_neutral, write_neutral_draws
from pipeline.reconcilers.records import Report
from pipeline.reconcilers.summarise import _row_eta_and_var
from tests.unit.test_reconcile_neutral import SIGMA, _report

SIDE_AT_LEAST = 30  # unlabelled, 300 BC, "at least"
SIDE_UP_TO = 20  # unlabelled, 1850, "up to"; the level anchor removes g and a_era from it
SIDE_POINT = 10


def _bound_report(
    report_id: int, side_id: int, battle_id: int, year: int, *, at_least: bool
) -> Report:
    base = _report(report_id, side_id, battle_id, "unlabelled", year=year)
    return Report(**{**base.__dict__, "is_lower_bound": at_least, "is_upper_bound": not at_least})


def _bound_summary(*, with_nu: bool = False) -> tuple[Design, NeutralSummary, np.ndarray]:
    import arviz as az

    reports = [
        _bound_report(1, SIDE_AT_LEAST, 3, -300, at_least=True),
        _report(2, SIDE_POINT, 1),
        _bound_report(3, SIDE_UP_TO, 1, 1850, at_least=False),
        _report(4, SIDE_UP_TO, 1),
    ]
    design = build_design(reports, quantity="troops", ancient_cutoff_year=500)
    chains, per_chain = 2, 500
    index = (np.arange(chains * per_chain, dtype=np.float64) / 500.0).reshape(chains, per_chain)
    regimes = design.coords()["regime"]
    g_regime = np.zeros((chains, per_chain, len(regimes)))
    g_regime[:, :, regimes.index("unlabelled")] = 2.0 * index
    posterior = {
        "mu_side": np.repeat(index[:, :, None], design.n_sides, axis=2),
        "m0": 9.0 - 4.0 * index,
        "s0": np.full((chains, per_chain), 1.0),
        "g_regime": g_regime,
        "a_era": 3.0 * index,
        "offset_bar": 4.0 * index,
        "beta_source": np.zeros((chains, per_chain, design.n_sources)),
        "delta_level": np.zeros((chains, per_chain, len(design.levels))),
        "sigma_source": np.full((chains, per_chain, design.n_sources), SIGMA),
        "lambda_upper": 0.26 + 0.01 * index,
        "lambda_lower": 0.07 + 0.01 * index,
    }
    if with_nu:
        posterior["nu"] = np.full((chains, per_chain), 5.0)
    idata = az.from_dict(
        posterior=posterior,
        coords={
            "side": [str(s) for s in design.side_ids],
            "regime": regimes,
            "source_key": design.coords()["source_key"],
            "level": list(design.levels),
        },
        dims={
            "mu_side": ["side"],
            "g_regime": ["regime"],
            "beta_source": ["source_key"],
            "delta_level": ["level"],
            "sigma_source": ["source_key"],
        },
    )
    summary = summarise_neutral(
        idata, design, {SIDE_AT_LEAST: 3, SIDE_POINT: 1, SIDE_UP_TO: 1}, run_id=5, ci_mass=0.95
    )
    return design, summary, index.reshape(-1)


def test_export_maps_the_stated_direction_once() -> None:
    design, summary, _ = _bound_summary()
    bounds = summary.likelihood.bounds if summary.likelihood else None
    assert bounds is not None
    side_ids = np.asarray(design.side_ids)[bounds.side_pos]

    by_side = {int(s): int(d) for s, d in zip(side_ids, bounds.direction, strict=True)}

    # "at least X" is design.censor_upper_at (pm.Censored's upper) -> +1, "up to" -> -1.
    assert by_side == {SIDE_AT_LEAST: 1, SIDE_UP_TO: -1}
    assert set(design.side_index[design.censor_upper_at]) == {design.side_ids.index(SIDE_AT_LEAST)}
    np.testing.assert_allclose(sorted(bounds.log_x), sorted(math.log(10_000.0 * r) for r in (1, 3)))


def test_export_offset_is_eta_minus_mu_at_the_posterior_mean_with_the_level_anchor() -> None:
    design, summary, index = _bound_summary()
    bounds = summary.likelihood.bounds if summary.likelihood else None
    assert bounds is not None
    g_mean, a_mean = 2.0 * float(index.mean()), 3.0 * float(index.mean())
    anchored_row = int(design.censor_lower_at[0])
    ancient_row = int(design.censor_upper_at[0])
    at_least = int(np.flatnonzero(bounds.direction == 1)[0])
    up_to = int(np.flatnonzero(bounds.direction == -1)[0])

    # A row dated 1800 or later has g and a_era removed: its offset is zero here.
    assert design.year_of_row[anchored_row] >= 1800
    assert bounds.c_mean[up_to] == pytest.approx(0.0, abs=1e-12)
    assert bounds.c_mean[at_least] == pytest.approx(g_mean + a_mean * design.era[ancient_row])
    assert bounds.sd[at_least] == pytest.approx(SIGMA)
    # The same arithmetic the model's eta uses.
    eta, _ = _row_eta_and_var(
        lambda name: {
            "mu_side": np.full((1, design.n_sides), index.mean()),
            "beta_source": np.zeros((1, design.n_sources)),
            "g_regime": np.array([[0.0 if r != "unlabelled" else g_mean for r in design.regimes]]),
            "delta_level": np.zeros((1, len(design.levels))),
            "a_era": np.array([a_mean]),
            "sigma_source": np.full((1, design.n_sources), SIGMA),
        }[name],
        design,
        np.array([ancient_row]),
    )
    assert bounds.c_mean[at_least] == pytest.approx(float(eta[0, 0] - index.mean()))


def test_export_carries_excess_means_row_aligned_with_the_draws_and_the_version(
    tmp_path: Path,
) -> None:
    _, summary, _ = _bound_summary()
    bounds = summary.likelihood.bounds if summary.likelihood else None
    assert bounds is not None
    assert bounds.nu_upper_draws.shape == summary.draws.shape[:1]
    assert bounds.c_loadings.shape == (2, len(summary.likelihood.loading_names))  # type: ignore[union-attr]

    path = write_neutral_draws(
        summary, processed_root=tmp_path, run_id=5, database="db", started_at="t0"
    )

    with np.load(path) as data:
        assert int(data["bnd_version"]) == BOUND_EXPORT_VERSION
        np.testing.assert_allclose(data["bnd_nu_upper_draws"], bounds.nu_upper_draws)
        assert set(data["bnd_dir"].tolist()) == {-1, 1}
        assert data["bnd_c_loadings"].shape[0] == data["bnd_side_pos"].shape[0]


def test_export_refuses_bound_rows_unless_the_family_is_normal() -> None:
    with pytest.raises(ValueError, match="likelihood_family: normal"):
        _bound_summary(with_nu=True)
