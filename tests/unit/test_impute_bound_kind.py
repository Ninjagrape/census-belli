"""Per-kind "at least" excess in impute: file versions, one joint draw, row-kind indexing."""

from __future__ import annotations

from pathlib import Path
from typing import Any

import numpy as np
import pytest
from scipy.stats import exponnorm

from pipeline.imputers.bounds import (
    BoundDiagnostics,
    condition_on_bounds,
    excess_inverse_means,
)
from pipeline.imputers.likelihood import likelihoods_from_draws, load_neutral_draws
from pipeline.imputers.records import BoundModel, BoundRows
from tests.unit.test_impute_likelihood import N_DRAWS, write_draws


def _rows(kind: list[int], direction: list[int], names: tuple[str, ...]) -> BoundRows:
    n = len(kind)
    return BoundRows(
        side_ids=tuple(range(1, n + 1)),
        z=np.zeros(n),
        z_loading=None,
        direction=np.array(direction),
        sd=np.full(n, 0.3),
        ref_lo=np.full(n, np.nan),
        ref_hi=np.full(n, np.nan),
        local=np.arange(n),
        kind=np.array(kind),
        kind_names=names,
    )


def _file(path: Path, *, version: int, lower: np.ndarray, upper: np.ndarray) -> Path:
    extra: dict[str, Any] = {
        "bnd_version": np.int64(version),
        "bnd_side_pos": np.array([2, 2]),
        "bnd_log_x": np.array([9.5, 9.7]),
        "bnd_dir": np.array([1, 1], dtype=np.int8),
        "bnd_c_mean": np.array([0.1, 0.1]),
        "bnd_c_loadings": np.zeros((2, 0)),
        "bnd_sd": np.array([0.3, 0.3]),
        "bnd_nu_upper_draws": upper,
        "bnd_nu_lower_draws": lower,
    }
    if version >= 2:
        extra["bnd_kind"] = np.array([0, 1])
        extra["bnd_kind_names"] = np.array(["stated", "derived_partial"])
    return write_draws(
        path,
        side_ids=(1, 2, 3),
        battle_ids=(1, 1, 2),
        has_point=(True, False, False),
        theta=extra,
    )


def test_a_v2_file_loads_with_one_excess_column_per_kind(tmp_path: Path) -> None:
    lower = np.column_stack([np.full(N_DRAWS, 0.3), np.full(N_DRAWS, 0.05)])
    path = _file(tmp_path / "v2.npz", version=2, lower=lower, upper=np.full(N_DRAWS, np.nan))

    neutral = load_neutral_draws(path)
    liks, stats = likelihoods_from_draws(neutral, {1, 2, 3})

    assert neutral.bounds is not None
    assert neutral.bounds.kind_names == ("stated", "derived_partial")
    assert stats.bound is not None and stats.bound.nu_at_least.shape == (N_DRAWS, 2)
    # 0 upper rows: the NaN upper draws are never read.
    up_to, at_least = stats.bound.pick(3)
    assert at_least.tolist() == [0.3, 0.05]
    by_battle = {lik.battle_id: lik.bounds for lik in liks}
    assert by_battle[2] is not None and by_battle[2].kind_labels == ("stated", "derived_partial")


def test_a_v1_file_is_read_as_one_pooled_kind(tmp_path: Path) -> None:
    path = _file(
        tmp_path / "v1.npz", version=1, lower=np.full(N_DRAWS, 0.07), upper=np.full(N_DRAWS, 0.26)
    )

    neutral = load_neutral_draws(path)
    _, stats = likelihoods_from_draws(neutral, {1, 2, 3})

    assert neutral.bounds is not None
    assert neutral.bounds.kind_names == ("pooled",)
    assert neutral.bounds.nu_lower_draws.shape == (N_DRAWS, 1)
    assert not neutral.bounds.kind.any()
    assert stats.bound is not None
    assert stats.bound.pick(None)[1].tolist() == pytest.approx([0.07])


def test_an_unknown_version_still_raises(tmp_path: Path) -> None:
    path = _file(
        tmp_path / "v9.npz", version=9, lower=np.full(N_DRAWS, 0.07), upper=np.full(N_DRAWS, 0.26)
    )

    with pytest.raises(ValueError, match="bnd_version 9"):
        load_neutral_draws(path)


def test_a_v2_file_with_the_wrong_lower_shape_is_refused(tmp_path: Path) -> None:
    path = _file(
        tmp_path / "bad.npz", version=2, lower=np.full(N_DRAWS, 0.07), upper=np.full(N_DRAWS, 0.26)
    )

    with pytest.raises(ValueError, match="bnd_nu_lower_draws has shape"):
        load_neutral_draws(path)


def test_a_kind_with_rows_needs_usable_draws_but_an_unused_kind_may_be_nan(tmp_path: Path) -> None:
    unused_nan = np.column_stack([np.full(N_DRAWS, 0.3), np.full(N_DRAWS, np.nan)])
    path = _file(tmp_path / "a.npz", version=2, lower=unused_nan, upper=np.full(N_DRAWS, np.nan))
    neutral = load_neutral_draws(path)
    assert neutral.bounds is not None
    # Both rows are used, so the NaN column (the second row's kind) is an error.
    with pytest.raises(ValueError, match=r"at least \(derived_partial\)"):
        likelihoods_from_draws(neutral, {1, 2, 3})


def test_pick_returns_every_kind_from_one_joint_draw() -> None:
    n = 6
    lower = np.column_stack([np.arange(1, n + 1) * 0.1, np.arange(1, n + 1) * 1.0])
    model = BoundModel("exgaussian", np.full(n, 0.2), lower, ("stated", "derived_partial"))

    for draw in range(n):
        _, at_least = model.pick(draw)
        # The columns of one draw keep their reconcile pairing (1 : 10 here).
        assert at_least[1] == pytest.approx(10 * at_least[0])
    assert model.pick(None)[1].tolist() == pytest.approx(lower.mean(axis=0).tolist())
    censored = BoundModel("censored", np.full(n, np.nan), lower, ("stated", "derived_partial"))
    assert np.isinf(censored.pick(0)[1]).all()


def test_inverse_excess_is_indexed_by_row_kind_not_direction() -> None:
    rows = _rows([0, 1, 1, 0], [1, 1, -1, -1], ("stated", "derived_partial"))

    inverse = excess_inverse_means(rows, (0.5, np.array([0.1, 0.4])))

    # at least/stated, at least/derived, up to (kind ignored), up to
    np.testing.assert_allclose(inverse, [10.0, 2.5, 2.0, 2.0])
    # A scalar at_least (older callers) still means one kind.
    single = _rows([0, 0], [1, -1], ("pooled",))
    np.testing.assert_allclose(excess_inverse_means(single, (0.5, 0.25)), [4.0, 2.0])
    # A flat excess is 0 for its kind only.
    np.testing.assert_allclose(
        excess_inverse_means(rows, (0.5, np.array([np.inf, 0.4]))), [0.0, 2.5, 2.0, 2.0]
    )


def test_estep_with_two_kind_nus_matches_brute_force_sampling() -> None:
    rng = np.random.default_rng(3)
    cov = 0.2 * np.eye(2) + np.ones((2, 2))
    z = np.array([0.8, -0.2])
    sd = np.array([0.3, 0.3])
    nus = np.array([0.1, 0.8])  # row 0 is "stated", row 1 is "derived_partial"
    rows = _rows([0, 1], [1, 1], ("stated", "derived_partial"))
    rows = BoundRows(**{**rows.__dict__, "z": z, "sd": sd})
    m = 40_000
    mean = np.tile(np.zeros(2), (m, 1))
    precision = np.tile(np.linalg.inv(cov), (m, 1, 1))

    def draw(inv_nu: np.ndarray) -> np.ndarray:
        post_mean, post_precision, _, _ = condition_on_bounds(mean, precision, rows, z, inv_nu, rng)
        chol = np.linalg.cholesky(post_precision)
        noise = np.linalg.solve(chol.transpose(0, 2, 1), rng.standard_normal(mean.shape + (1,)))
        out: np.ndarray = post_mean + noise[..., 0]
        return out

    y = draw(excess_inverse_means(rows, (0.3, nus)))

    prior = rng.multivariate_normal(np.zeros(2), cov, size=1_000_000)
    weight = np.ones(len(prior))
    for j in range(2):
        weight *= exponnorm.pdf(-z[j], nus[j] / sd[j], loc=-prior[:, j], scale=sd[j])
    weight /= weight.sum()
    is_mean = weight @ prior
    is_cov = ((prior - is_mean).T * weight) @ (prior - is_mean)

    np.testing.assert_allclose(y.mean(axis=0), is_mean, atol=0.02)
    np.testing.assert_allclose(np.cov(y.T), is_cov, atol=0.02)
    # One shared nu for both rows would give a visibly different answer.
    shared = draw(excess_inverse_means(_rows([0, 0], [1, 1], ("pooled",)), (0.3, 0.1)))
    assert abs(shared.mean(axis=0)[1] - is_mean[1]) > 0.05


def test_diagnostics_report_at_least_rows_per_kind() -> None:
    rows = _rows([0, 1], [1, 1], ("stated", "derived_partial"))
    diag = BoundDiagnostics()
    nu = (0.2, np.array([0.1, 0.5]))

    # Row 0 lands on the wrong side of its figure, row 1 on the right one.
    diag.record_values(rows, np.array([-1.0, 1.0]), np.zeros(2), nu)
    diag.record_excess(rows.direction, np.array([[0.2, 0.9]]), rows.kind_labels)
    summary = diag.summary()["at_least_by_kind"]

    assert summary["stated"]["wrong_side_share"] == 1.0
    assert summary["derived_partial"]["wrong_side_share"] == 0.0
    assert summary["derived_partial"]["median_excess"] == pytest.approx(0.9)
    # The expected wrong-side share uses each kind's own nu: the larger nu is less likely wrong.
    assert (
        summary["stated"]["model_implied_wrong_side_share"]
        != summary["derived_partial"]["model_implied_wrong_side_share"]
    )
    # The pooled direction counts the gates read are unchanged.
    assert diag.summary()["at_least"]["n_row_draws"] == 2
