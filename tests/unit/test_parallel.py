"""Parallel fits: the pool helper, and that the stages dispatch and write in order.

No database, no sampler: fits are deterministic fakes. The pool tests spawn real
worker processes, so the task functions live at module level.
"""

from __future__ import annotations

import time
from collections.abc import Callable
from pathlib import Path
from types import SimpleNamespace
from typing import Any, cast

import numpy as np
import pytest

from pipeline import parallel
from pipeline.parallel import ParallelTaskError, map_ordered, resolve_workers


def fake_fit(task: tuple[int, int]) -> tuple[int, float]:
    """A deterministic stand-in for a fit: the draw depends only on its own seed."""
    index, seed = task
    # Later tasks finish first, so ordering must come from the helper.
    time.sleep(0.05 * (3 - index % 4))
    return index, float(np.random.default_rng(seed).normal())


def exploding_fit(task: int) -> int:
    if task == 2:
        raise RuntimeError("sampler exploded")
    return task


TASKS = [(i, 100 + i) for i in range(6)]


def test_two_workers_match_inline_exactly() -> None:
    inline = list(map_ordered(fake_fit, TASKS, max_workers=1))
    pooled = list(map_ordered(fake_fit, TASKS, max_workers=2))

    assert pooled == inline


def test_results_keep_task_order() -> None:
    pooled = list(map_ordered(fake_fit, TASKS, max_workers=3))

    assert [index for index, _ in pooled] == [0, 1, 2, 3, 4, 5]


def test_worker_exception_names_the_task() -> None:
    with pytest.raises(ParallelTaskError, match=r"task fit 2 failed: RuntimeError: sampler"):
        list(map_ordered(exploding_fit, [0, 1, 2, 3], max_workers=2, describe=lambda t: f"fit {t}"))


def test_inline_lets_the_original_exception_through() -> None:
    with pytest.raises(RuntimeError, match="sampler exploded"):
        list(map_ordered(exploding_fit, [0, 1, 2, 3], max_workers=1))


def test_inline_is_lazy_and_stops_at_the_first_failure() -> None:
    seen: list[int] = []

    def record(task: int) -> int:
        seen.append(task)
        return task

    stream = map_ordered(record, [1, 2, 3], max_workers=1)

    assert next(stream) == 1 and seen == [1]


def test_one_worker_never_creates_a_pool(monkeypatch: pytest.MonkeyPatch) -> None:
    def no_pool(*args: object, **kwargs: object) -> object:
        raise AssertionError("a pool was created")

    monkeypatch.setattr(parallel, "ProcessPoolExecutor", no_pool)

    assert list(map_ordered(lambda t: t * 2, [1, 2, 3], max_workers=1)) == [2, 4, 6]
    # A single task needs no pool either.
    assert list(map_ordered(lambda t: t * 2, [5], max_workers=4)) == [10]


def test_resolve_workers_floors_at_one() -> None:
    assert resolve_workers(None, 3) == 3
    assert resolve_workers(0, 3) == 1
    assert resolve_workers("2", 3) == 2


# --- the model stage: rows in the parent, fits in workers, completion in order ----------------


class _FakeStore:
    """Records run-row writes in the order the parent makes them."""

    def __init__(self) -> None:
        self.events: list[tuple[str, Any]] = []
        self._next = 0

    def start_run(self, conn: Any, **kwargs: Any) -> int:
        self._next += 1
        self.events.append(("start", kwargs["model_type"]))
        return self._next

    def complete_run(self, conn: Any, run_id: int, summary: dict[str, Any]) -> None:
        self.events.append(("complete", run_id))


def _model_stage_harness(
    monkeypatch: pytest.MonkeyPatch, *, workers: int, joint: bool
) -> tuple[Any, _FakeStore, list[Any], Callable[[], Any]]:
    from pipeline.stages import model as model_stage

    stage: Any = model_stage

    fake_store = _FakeStore()
    monkeypatch.setattr(stage, "store", fake_store)
    monkeypatch.setattr(stage, "_joint_inputs", lambda conn, design: (np.zeros(1), np.ones(1)))
    ran: list[Any] = []

    def fake_run(task: Any) -> Any:
        ran.append(task)
        if isinstance(task, stage._JointTask):
            return stage._JointDone(
                SimpleNamespace(converged=True),
                None,
                {"converged": "true"},
            )
        draws = SimpleNamespace(tag=task.index) if task.keep_draws else None
        return stage._RoundDone(
            SimpleNamespace(converged=True, worst={}),
            None,
            draws,
            {"round": task.index},
        )

    monkeypatch.setattr(stage, "_run_model_task", fake_run)
    mp = SimpleNamespace(
        scale="neutral", joint_latent=joint, parallel_fits=workers, joint_sigma_w=1.0
    )
    rounds = [SimpleNamespace(index=i) for i in (10, 11, 12)]
    x_diffs = [np.full(2, float(i)) for i in range(3)]

    def run() -> Any:
        return stage._fit_rounds(
            None,
            owns_connection=False,
            mp=mp,
            design=SimpleNamespace(),
            rounds=rounds,
            x_diffs=x_diffs,
            imputation_run_id=7,
        )

    return stage, fake_store, ran, run


def test_model_stage_creates_rows_first_then_completes_in_order(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    stage, fake_store, ran, run = _model_stage_harness(monkeypatch, workers=1, joint=True)

    run()

    kinds = [e[0] for e in fake_store.events]
    # Every row (3 rounds, then the joint) exists before any fit result is written.
    assert kinds == ["start"] * 4 + ["complete"] * 4
    assert [e[1] for e in fake_store.events[:4]] == [
        "bradley_terry_round",
        "bradley_terry_round",
        "bradley_terry_round",
        "bradley_terry_joint_latent",
    ]
    # Inline is the sequential order: rounds, then the joint fit.
    assert [type(t).__name__ for t in ran] == ["_RoundTask"] * 3 + ["_JointTask"]
    assert [e[1] for e in fake_store.events[4:]] == [1, 2, 3, 4]


def test_model_stage_returns_results_in_round_order_with_the_middle_round_kept(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    _, _, _, run = _model_stage_harness(monkeypatch, workers=1, joint=False)

    results, kept, joint = run()

    assert [r.index for r in results] == [10, 11, 12]
    assert [r.run_id for r in results] == [1, 2, 3]
    assert kept is not None and kept[0].tag == 11  # the middle round
    assert joint is None


def test_model_stage_puts_the_joint_first_only_when_parallel(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    from pipeline import parallel as parallel_module

    stage, _, ran, run = _model_stage_harness(monkeypatch, workers=3, joint=True)
    # Same order the pool would receive, run inline so the fakes see it.
    monkeypatch.setattr(
        stage,
        "map_ordered",
        lambda fn, tasks, *, max_workers, describe: parallel_module.map_ordered(
            fn, tasks, max_workers=1, describe=describe
        ),
    )

    run()

    assert type(ran[0]).__name__ == "_JointTask"


# --- the reconcile stage: designs and counts in the parent, writes in sequential order ----------


def test_reconcile_dispatches_troops_published_neutral_then_casualties(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    from pipeline.stages import reconcile as reconcile_stage

    stage: Any = reconcile_stage

    events: list[tuple[str, str]] = []
    reports = [
        SimpleNamespace(quantity="troops", side_id=1, battle_id=1, year_astronomical=1800),
        SimpleNamespace(quantity="casualties", side_id=1, battle_id=1, year_astronomical=1800),
    ]
    monkeypatch.setattr(stage, "load_reports", lambda *a, **k: reports)
    monkeypatch.setattr(stage, "classify_sides", lambda *a, **k: ([], []))
    monkeypatch.setattr(stage, "write_unfillable", lambda *a, **k: None)
    monkeypatch.setattr(
        stage, "load_inflation_prior", lambda path: SimpleNamespace(**{"__dict__": {}})
    )
    monkeypatch.setattr(stage, "asdict", lambda obj: {})
    monkeypatch.setattr(stage.store, "start_model_run", lambda *a, **k: 5)
    monkeypatch.setattr(stage.store, "complete_model_run", lambda *a, **k: None)

    def note(kind: str, what: str) -> dict[str, Any]:
        events.append((kind, what))
        return {"worst": {}}

    def build(reports: Any, *, quantity: str, **kwargs: Any) -> Any:
        events.append(("design", quantity))
        return SimpleNamespace(quantity=quantity)

    monkeypatch.setattr(stage, "build_design", build)

    def fit(task: Any) -> Any:
        events.append(("fit", f"{task.quantity}/{task.kind}"))
        return stage._FitDone(SimpleNamespace(), {})

    monkeypatch.setattr(stage, "_run_fit_task", fit)
    monkeypatch.setattr(
        stage,
        "_write_quantity",
        lambda conn, done, task, *, counts: note("write", task.quantity),
    )
    monkeypatch.setattr(
        stage,
        "_write_neutral",
        lambda conn, done, **k: note("write", "troops/neutral"),
    )
    monkeypatch.setattr(stage, "_combined_worst", lambda per: {})
    monkeypatch.setattr(stage, "build_report", lambda **k: SimpleNamespace())
    monkeypatch.setattr(stage, "write_report", lambda *a, **k: None)
    monkeypatch.setattr(stage, "ModelPriors", SimpleNamespace(from_params=lambda p, quantity: None))

    stage._run_body(
        None,
        params={"processed_root": str(tmp_path)},
        processed_root=tmp_path,
        ancient_cutoff_year=500,
        ci_mass=0.95,
        model_type="x",
        inflation_path=tmp_path / "x.yaml",
        owns_connection=False,
    )

    # Designs are built up front (they mutate the counters); then, per task, fit
    # then write, in the sequential order.
    assert events == [
        ("design", "troops"),
        ("design", "casualties"),
        ("fit", "troops/published"),
        ("write", "troops"),
        ("fit", "troops/neutral"),
        ("write", "troops/neutral"),
        ("fit", "casualties/published"),
        ("write", "casualties"),
    ]


# --- the evaluate fit job -----------------------------------------------------------------------


def test_fit_job_turns_an_exception_into_an_error_and_strips_traces(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    from pipeline.evaluators import fit as fit_module
    from pipeline.evaluators.fit import FitJob, PooledResult, RoundFit, run_fit_job

    class Outcome:
        def stripped(self) -> str:
            return "stripped"

    def fake_pooled(design: Any, x_diffs: Any, mp: Any, *, seed: int, label: str, **kw: Any) -> Any:
        if label == "boom":
            raise RuntimeError("sampler exploded")
        rounds = [RoundFit(0, cast(Any, Outcome()), None, None, np.zeros(1))]
        return PooledResult(rounds, True, {"seed": seed, **kw}, None)

    monkeypatch.setattr(fit_module, "fit_pooled", fake_pooled)
    ok = run_fit_job(
        FitJob("ok", cast(Any, None), [], cast(Any, None), 9, {"priors": 1}, strip=True)
    )
    bad = run_fit_job(FitJob("boom", cast(Any, None), [], cast(Any, None), 9, {}))

    assert ok.result is not None and cast(Any, ok.result.rounds[0].outcome) == "stripped"
    assert ok.result.worst == {"seed": 9, "priors": 1}
    assert bad.result is None and bad.error == "RuntimeError: sampler exploded"
