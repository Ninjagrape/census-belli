"""The sens_beta_force script's variant filter, table and the shared inputs helper."""

from __future__ import annotations

from pathlib import Path
from types import SimpleNamespace
from typing import Any

import pytest
import yaml

from pipeline.stages import evaluate as evaluate_module
from scripts import sens_beta_force as script
from tests.unit.evaluators_helpers import ROOT, _mp, _params


def _bf(mean: float) -> dict[str, float | int]:
    return {"mean": mean, "sd": 0.1, "fmi": 0.2, "between": 0.04, "n_rounds": 5, "mc_se": 0.09}


def test_filter_keeps_only_observed_only() -> None:
    raw = yaml.safe_load((ROOT / "agents" / "evaluate.yaml").read_text(encoding="utf-8"))
    kept = script.observed_only_variants(raw["params"]["sensitivity_variants"])
    assert [v["name"] for v in kept] == ["observed_only"]


def test_filter_raises_without_observed_only() -> None:
    with pytest.raises(ValueError, match="observed_only"):
        script.observed_only_variants([{"name": "other"}])


def test_table_rows_cover_the_four_fits() -> None:
    summary = {
        "baseline": {"beta_force": _bf(0.5)},
        "noise_floor": {"status": "ok", "beta_force": _bf(0.51)},
        "variants": [
            {"name": "observed_only", "counts": {"n_battles": 40}, "beta_force": _bf(0.7)}
        ],
        "observed_only_imputed_subset": {"counts": {"n_battles": 40}, "beta_force": _bf(0.6)},
    }
    rows = script.build_table(summary, 100)
    assert [r["fit"] for r in rows] == [
        "baseline",
        "noise_floor",
        "observed_only",
        "observed_only_imputed_subset",
    ]
    assert [r["n_battles"] for r in rows] == [100, 100, 40, 40]
    assert rows[2]["mean"] == 0.7 and rows[2]["mc_se"] == 0.09
    assert "observed_only_imputed_subset" in script.format_table(rows)


def test_table_tolerates_missing_fits() -> None:
    summary: dict[str, Any] = {
        "baseline": {"beta_force": None},
        "noise_floor": None,
        "variants": [],
        "observed_only_imputed_subset": None,
    }
    rows = script.build_table(summary, 10)
    assert rows[2]["mean"] is None and rows[3]["n_battles"] is None
    script.format_table(rows)


def test_evaluate_builds_sensitivity_inputs_through_the_helper(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    class Stop(Exception):
        pass

    seen: list[Any] = []

    def fake_build(conn: Any, prep: Any, mp: Any, params: Any) -> Any:
        seen.append((conn, prep, mp, params))
        raise Stop

    monkeypatch.setattr(evaluate_module, "run_cross_validation", lambda *a, **k: object())
    monkeypatch.setattr(evaluate_module, "build_sensitivity_inputs", fake_build)
    prep = SimpleNamespace(design=object(), published=object(), x_diffs=[], measured=(), rounds=[])
    mp, params = _mp(), _params(tmp_path)
    with pytest.raises(Stop):
        evaluate_module._evaluate("conn", prep, mp, params, SimpleNamespace(), {})  # type: ignore[arg-type]
    assert seen == [("conn", prep, mp, params)]
