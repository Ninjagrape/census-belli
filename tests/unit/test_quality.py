"""Unit tests for the quality gate runner.

The central guarantee under test is that a failing check actually fails. The
previous placeholder returned ``passed=True`` unconditionally, so every one of
these assertions would have passed vacuously against it except by accident.
"""

from __future__ import annotations

import hashlib
import json
from contextlib import AbstractContextManager, nullcontext
from pathlib import Path
from typing import Any

import pytest
import yaml

from pipeline.quality import (
    DEFAULT_MAX_RHAT,
    DEFAULT_MIN_ESS_BULK,
    QualityRunner,
    Severity,
    StageResult,
    ThresholdParamError,
    ThresholdParseError,
    has_blocking_failure,
    parse_threshold,
    resolve_threshold_params,
)

AGENTS_DIR = Path(__file__).resolve().parents[2] / "agents"


# ─── Stub connection ─────────────────────────────────────────────────────────


class _StubResult:
    def __init__(self, value: Any) -> None:
        self._value = value

    def scalar(self) -> Any:
        return self._value


class StubConnection:
    """Returns a canned scalar, or raises, without needing a real database."""

    def __init__(self, value: Any = 0, raises: Exception | None = None) -> None:
        self._value = value
        self._raises = raises
        self.executed: list[Any] = []
        self.savepoints = 0

    def begin_nested(self) -> AbstractContextManager[None]:
        """Stand in for SQLAlchemy's SAVEPOINT context manager.

        The runner wraps every check in one so a failing statement cannot abort
        the transaction the later checks depend on. Rollback has no meaning
        against a stub, so this only records that a savepoint was taken; the
        isolation itself is proven against a real database in
        tests/integration/test_quality_gates.py.
        """
        self.savepoints += 1
        return nullcontext()

    def execute(self, statement: Any) -> _StubResult:
        self.executed.append(statement)
        if self._raises is not None:
            raise self._raises
        return _StubResult(self._value)


# ─── Threshold parsing ───────────────────────────────────────────────────────


@pytest.mark.parametrize(
    ("raw", "operator", "value"),
    [
        (">= 3000", ">=", 3000.0),
        ("< 0.10", "<", 0.10),
        ("= 0", "=", 0.0),
        ("< 2.0", "<", 2.0),
        ("> 0.55", ">", 0.55),
        ("< 100", "<", 100.0),
        ("< 200", "<", 200.0),
        ("< 50", "<", 50.0),
        (">= 0.85", ">=", 0.85),
        (">= 0.90", ">=", 0.90),
        (">= 0.99", ">=", 0.99),
        (">= 2.0", ">=", 2.0),
        ("> 0", ">", 0.0),
        ("p > 0.01", ">", 0.01),  # statistical tests carry a leading label
        ("  >=   1e3  ", ">=", 1000.0),  # whitespace and exponent notation
        ("<= -1.5", "<=", -1.5),
    ],
)
def test_parse_threshold_numeric_forms(raw: str, operator: str, value: float) -> None:
    parsed = parse_threshold(raw)
    assert parsed.operator == operator
    assert parsed.value == pytest.approx(value)


def test_parse_threshold_boolean() -> None:
    parsed = parse_threshold("= true")
    assert parsed.operator == "="
    assert parsed.value is True
    assert parsed.compare(True) is True
    assert parsed.compare(False) is False


@pytest.mark.parametrize(
    "raw",
    [
        "",
        "   ",
        "definitely not a threshold",
        "all rhat < 1.02 and ess_bulk > 800 for skill parameters",
        ">=",
        "3000",
    ],
)
def test_parse_threshold_rejects_unparseable(raw: str) -> None:
    with pytest.raises(ThresholdParseError):
        parse_threshold(raw)


@pytest.mark.parametrize(
    ("raw", "actual", "expected"),
    [
        (">= 3000", 3000, True),
        (">= 3000", 2999, False),
        ("< 0.10", 0.09, True),
        ("< 0.10", 0.10, False),
        ("= 0", 0, True),
        ("= 0", 1, False),
        ("> 0.55", 0.56, True),
        ("> 0.55", 0.55, False),
        ("<= 5", 5, True),
        ("<= 5", 6, False),
    ],
)
def test_threshold_comparison_boundaries(raw: str, actual: float, expected: bool) -> None:
    assert parse_threshold(raw).compare(actual) is expected


def test_threshold_rejects_ordering_on_boolean() -> None:
    with pytest.raises(ThresholdParseError):
        parse_threshold("> true").compare(True)


# ─── SQL checks ──────────────────────────────────────────────────────────────


def test_sql_check_passes_when_threshold_met() -> None:
    check = {
        "name": "min_battles_crawled",
        "check": "SELECT COUNT(*) FROM crawl_log",
        "threshold": ">= 3000",
        "severity": "error",
    }
    result = QualityRunner(StubConnection(value=3500)).run_one(check)

    assert result.passed is True
    assert result.actual_value == 3500
    assert result.severity is Severity.ERROR


def test_sql_check_fails_when_threshold_missed() -> None:
    """The regression that matters: a failing check must report passed=False."""
    check = {
        "name": "min_battles_crawled",
        "check": "SELECT COUNT(*) FROM crawl_log",
        "threshold": ">= 3000",
        "severity": "error",
    }
    result = QualityRunner(StubConnection(value=12)).run_one(check)

    assert result.passed is False
    assert result.actual_value == 12
    assert "Expected >= 3000" in result.message


def test_sql_check_fails_without_connection() -> None:
    """No database must not be mistaken for a clean gate."""
    check = {
        "name": "some_check",
        "check": "SELECT 1",
        "threshold": "= 1",
        "severity": "error",
    }
    result = QualityRunner(None).run_one(check)

    assert result.passed is False
    assert "No database connection" in result.message


def test_sql_check_fails_on_null_result() -> None:
    check = {
        "name": "error_rate",
        "check": "SELECT COUNT(*) / NULLIF(COUNT(*), 0) FROM crawl_log",
        "threshold": "< 0.10",
        "severity": "warning",
    }
    result = QualityRunner(StubConnection(value=None)).run_one(check)

    assert result.passed is False
    assert result.actual_value is None
    assert "NULL" in result.message


def test_sql_check_fails_on_execution_error() -> None:
    check = {
        "name": "broken",
        "check": "SELECT * FROM table_that_does_not_exist",
        "threshold": "= 0",
        "severity": "error",
    }
    runner = QualityRunner(StubConnection(raises=RuntimeError("relation does not exist")))
    result = runner.run_one(check)

    assert result.passed is False
    assert "SQL execution failed" in result.message


def test_prose_check_without_method_fails_rather_than_passes() -> None:
    """agents/model.yaml carries prose in `check:` with no parseable threshold."""
    check = {
        "name": "skill_distribution_sensible",
        "check": "The posterior mean skill for the median general should be close to 0",
        "threshold": "",
        "severity": "warning",
    }
    result = QualityRunner(StubConnection(value=0)).run_one(check)

    assert result.passed is False
    assert "method" in result.message


# ─── Non-SQL method checks ───────────────────────────────────────────────────


def test_unknown_method_fails() -> None:
    check = {"name": "mystery", "method": "telepathy", "severity": "warning"}
    result = QualityRunner(None).run_one(check)

    assert result.passed is False
    assert "Unknown check method" in result.message
    assert "not implemented" in result.message


# ─── Severity and blocking ───────────────────────────────────────────────────


def test_unknown_severity_defaults_to_warning() -> None:
    check = {"name": "x", "check": "SELECT 1", "threshold": "= 1", "severity": "catastrophic"}
    result = QualityRunner(StubConnection(value=1)).run_one(check)

    assert result.severity is Severity.WARNING


def test_has_blocking_failure_only_for_errors() -> None:
    checks = [
        {"name": "warn", "check": "SELECT 1", "threshold": "= 0", "severity": "warning"},
        {"name": "ok", "check": "SELECT 1", "threshold": "= 1", "severity": "error"},
    ]
    results = QualityRunner(StubConnection(value=1)).run_all(checks)

    assert [r.passed for r in results] == [False, True]
    assert has_blocking_failure(results) is False

    blocking = [
        {"name": "bad", "check": "SELECT 1", "threshold": "= 0", "severity": "error"},
    ]
    assert has_blocking_failure(QualityRunner(StubConnection(value=1)).run_all(blocking)) is True


def test_run_all_preserves_spec_order() -> None:
    checks = [
        {"name": "a", "check": "SELECT 1", "threshold": "= 1", "severity": "warning"},
        {"name": "b", "method": "telepathy", "severity": "warning"},
        {"name": "c", "check": "SELECT 1", "threshold": "= 1", "severity": "warning"},
    ]
    results = QualityRunner(StubConnection(value=1)).run_all(checks)

    assert [r.name for r in results] == ["a", "b", "c"]


# ─── StageResult halt semantics ──────────────────────────────────────────────


def test_continue_with_logging_does_not_halt() -> None:
    result = StageResult(
        stage="extract",
        success=False,
        duration_seconds=1.0,
        on_failure="continue_with_logging",
    )
    assert result.halts_pipeline is False


def test_pause_and_alert_halts() -> None:
    result = StageResult(
        stage="crawl",
        success=False,
        duration_seconds=1.0,
        on_failure="pause_and_alert",
    )
    assert result.halts_pipeline is True


def test_success_never_halts() -> None:
    result = StageResult(
        stage="crawl",
        success=True,
        duration_seconds=1.0,
        on_failure="pause_and_alert",
    )
    assert result.halts_pipeline is False


# ─── Every real spec's thresholds must be handled ────────────────────────────


def _spec_params(stage: str) -> dict[str, Any]:
    spec = yaml.safe_load((AGENTS_DIR / f"{stage}.yaml").read_text(encoding="utf-8"))
    return dict(spec.get("params") or {})


def _spec_checks() -> list[tuple[str, dict[str, Any]]]:
    pairs: list[tuple[str, dict[str, Any]]] = []
    for path in sorted(AGENTS_DIR.glob("*.yaml")):
        spec = yaml.safe_load(path.read_text(encoding="utf-8"))
        for check in spec.get("quality_checks", []) or []:
            pairs.append((path.stem, check))
    return pairs


def test_agents_dir_has_checks_to_test() -> None:
    assert len(_spec_checks()) > 0, "No quality checks found in agents/*.yaml"


def test_every_spec_check_is_either_sql_or_method() -> None:
    """A check with neither a parseable threshold nor a method can never pass."""
    orphans = []
    for stage, check in _spec_checks():
        if check.get("method") is not None:
            continue
        try:
            # Specs write thresholds as `{params.x}` placeholders; the runner
            # resolves them from the spec's own params before parsing.
            raw = resolve_threshold_params(str(check.get("threshold", "")), _spec_params(stage))
            parse_threshold(raw)
        except (ThresholdParseError, ThresholdParamError):
            orphans.append(f"{stage}.{check.get('name')}")

    assert orphans == [], (
        "These checks declare no `method:` and no parseable `threshold:`, so they "
        f"will always fail: {orphans}"
    )


def test_no_spec_check_sends_prose_to_the_database() -> None:
    """A check without a `method:` must hold real SQL, not an English description.

    Prose in `check:` reaches Postgres as a query and fails with a syntax error
    that reads like a database problem rather than a spec problem.
    """
    prose = []
    for stage, check in _spec_checks():
        if check.get("method") is not None:
            continue
        sql = str(check.get("check", "")).strip().upper()
        if not (sql.startswith("SELECT") or sql.startswith("WITH")):
            prose.append(f"{stage}.{check.get('name')}")

    assert prose == [], (
        "These checks declare no `method:` but their `check:` is not SQL, so the "
        f"text would be executed as a query: {prose}"
    )


def test_every_spec_method_is_registered() -> None:
    """A `method:` the runner does not know produces 'Unknown check method'."""
    from pipeline.quality import UNIMPLEMENTED_METHODS

    unregistered = {
        f"{stage}.{check.get('name')}": check["method"]
        for stage, check in _spec_checks()
        if check.get("method") is not None and check["method"] not in UNIMPLEMENTED_METHODS
    }

    assert unregistered == {}, (
        f"These specs name check methods the runner does not recognise: {unregistered}"
    )


# ─── diagnostics_json method handler ─────────────────────────────────────────


class _DiagnosticsRow:
    """One model_runs row as the handler's query returns it."""

    def __init__(self, run_id: int, diagnostics: Any) -> None:
        self.run_id = run_id
        self.diagnostics = diagnostics

    def __getitem__(self, index: int) -> Any:
        return (self.run_id, self.diagnostics)[index]


class _DiagnosticsResult:
    def __init__(self, row: _DiagnosticsRow | None) -> None:
        self._row = row

    def first(self) -> _DiagnosticsRow | None:
        return self._row

    def fetchone(self) -> _DiagnosticsRow | None:
        return self._row

    def one_or_none(self) -> _DiagnosticsRow | None:
        return self._row

    def mappings(self) -> _DiagnosticsResult:
        return self

    def scalar(self) -> Any:
        return None if self._row is None else self._row.run_id


class DiagnosticsConnection:
    """Serves scripted model_runs rows, newest first.

    The handler asks for one row with ORDER BY run_id DESC LIMIT 1, so this
    stub holds the rows in the order the database would return them and hands
    back the head of the list.
    """

    def __init__(self, rows: list[_DiagnosticsRow] | None = None) -> None:
        self.rows = rows or []
        self.executed: list[Any] = []
        self.savepoints = 0

    def begin_nested(self) -> AbstractContextManager[None]:
        self.savepoints += 1
        return nullcontext()

    def execute(self, statement: Any, parameters: Any = None) -> _DiagnosticsResult:
        self.executed.append((statement, parameters))
        return _DiagnosticsResult(self.rows[0] if self.rows else None)


def _diagnostics_check(**params: Any) -> dict[str, Any]:
    """Build a diagnostics_json check with the given params."""
    base: dict[str, Any] = {"model_type": "source_disagreement"}
    base.update(params)
    return {
        "name": "model_convergence",
        "check": "all rhat < 1.05 and ess_bulk > 400 for all parameters",
        "method": "diagnostics_json",
        "params": base,
        "severity": "error",
    }


def _worst(max_rhat: float, min_ess_bulk: float, divergences: int) -> dict[str, Any]:
    return {
        "schema_version": 1,
        "worst": {
            "max_rhat": max_rhat,
            "min_ess_bulk": min_ess_bulk,
            "divergences": divergences,
        },
    }


def test_diagnostics_json_passes_when_the_latest_run_of_that_type_is_converged() -> None:
    conn = DiagnosticsConnection([_DiagnosticsRow(7, _worst(1.004, 1180.0, 0))])
    result = QualityRunner(conn).run_one(_diagnostics_check())
    assert result.passed, result.message


def test_diagnostics_json_fails_when_no_completed_run_of_that_model_type_exists() -> None:
    # An absent run must not read as a clean gate: before the stage has ever
    # run there is nothing to have converged.
    result = QualityRunner(DiagnosticsConnection([])).run_one(_diagnostics_check())
    assert not result.passed
    assert "source_disagreement" in result.message


def test_diagnostics_json_fails_rather_than_passes_when_diagnostics_is_null() -> None:
    # A run that finished without recording diagnostics is a gap in the audit
    # trail, not evidence of convergence.
    conn = DiagnosticsConnection([_DiagnosticsRow(3, None)])
    assert not QualityRunner(conn).run_one(_diagnostics_check()).passed


def test_diagnostics_json_fails_when_the_check_declares_no_model_type() -> None:
    # Defaulting would read some other stage's run and pass this stage on a
    # different model's convergence.
    check = _diagnostics_check()
    del check["params"]
    conn = DiagnosticsConnection([_DiagnosticsRow(7, _worst(1.0, 5000.0, 0))])
    result = QualityRunner(conn).run_one(check)
    assert not result.passed
    assert "model_type" in result.message


def test_diagnostics_json_reads_its_thresholds_from_the_check_params_when_given() -> None:
    # rhat 1.03 clears the module default of 1.05 but not a spec that asks for
    # 1.01, so the spec's number has to be the one that decides.
    conn = DiagnosticsConnection([_DiagnosticsRow(7, _worst(1.03, 5000.0, 0))])
    strict = QualityRunner(conn).run_one(_diagnostics_check(max_rhat=1.01))
    lenient = QualityRunner(conn).run_one(_diagnostics_check(max_rhat=1.10))
    assert not strict.passed
    assert lenient.passed


def test_diagnostics_json_falls_back_to_the_module_default_thresholds() -> None:
    conn = DiagnosticsConnection([_DiagnosticsRow(7, _worst(1.04, DEFAULT_MIN_ESS_BULK + 1, 0))])
    assert QualityRunner(conn).run_one(_diagnostics_check()).passed

    conn = DiagnosticsConnection([_DiagnosticsRow(7, _worst(DEFAULT_MAX_RHAT + 0.01, 5000.0, 0))])
    assert not QualityRunner(conn).run_one(_diagnostics_check()).passed


def test_diagnostics_json_fails_when_divergences_exceed_the_limit() -> None:
    # Divergent transitions mean the sampler did not explore the posterior, so
    # a clean rhat alongside them is not reassurance.
    conn = DiagnosticsConnection([_DiagnosticsRow(7, _worst(1.001, 5000.0, 4))])
    result = QualityRunner(conn).run_one(_diagnostics_check())
    assert not result.passed
    assert "divergence" in result.message.lower()


def test_diagnostics_json_rolls_up_when_the_payload_has_no_worst_object() -> None:
    # An older schema_version wrote per-model objects and no rollup. The gate
    # must still take the worst across them rather than reporting no metrics.
    payload = {
        "schema_version": 1,
        "troops": {"max_rhat": 1.002, "min_ess_bulk": 800.0, "divergences": 0},
        "casualties": {"max_rhat": 1.30, "min_ess_bulk": 600.0, "divergences": 0},
    }
    conn = DiagnosticsConnection([_DiagnosticsRow(7, payload)])
    result = QualityRunner(conn).run_one(_diagnostics_check())
    assert not result.passed, "the worse of the two rhats should decide"


def test_diagnostics_json_reports_no_connection_rather_than_passing() -> None:
    result = QualityRunner(None).run_one(_diagnostics_check())
    assert not result.passed
    assert "connection" in result.message.lower()


def test_diagnostics_json_takes_a_savepoint_like_every_other_check() -> None:
    # Postgres aborts the whole transaction on a failed statement, so a check
    # that does not isolate itself makes every later check report someone
    # else's error instead of its own verdict.
    conn = DiagnosticsConnection([_DiagnosticsRow(7, _worst(1.0, 5000.0, 0))])
    QualityRunner(conn).run_one(_diagnostics_check())
    assert conn.savepoints == 1


def test_every_registered_handler_is_also_a_declared_method() -> None:
    """METHOD_HANDLERS and UNIMPLEMENTED_METHODS must not drift apart."""
    from pipeline.quality import METHOD_HANDLERS, UNIMPLEMENTED_METHODS

    assert set(METHOD_HANDLERS) <= set(UNIMPLEMENTED_METHODS)


def test_every_diagnostics_json_check_in_every_spec_declares_a_model_type() -> None:
    """A diagnostics_json gate with no model_type can never pass."""
    missing = [
        f"{stage}.{check.get('name')}"
        for stage, check in _spec_checks()
        if check.get("method") == "diagnostics_json"
        and not (check.get("params") or {}).get("model_type")
    ]

    assert missing == [], (
        "These diagnostics_json checks name no params.model_type, so the handler "
        f"cannot tell which model run to read: {missing}"
    )


def test_diagnostics_json_fails_when_the_converged_flag_is_not_true() -> None:
    """A pooling stage's own all-fits verdict must be honoured when present."""
    payload = {**_worst(1.001, 5000.0, 0), "converged": "false"}
    conn = DiagnosticsConnection([_DiagnosticsRow(9, payload)])

    result = QualityRunner(conn).run_one(_diagnostics_check())

    assert result.passed is False
    assert "converged" in result.message


def test_diagnostics_json_passes_when_the_converged_flag_is_true_or_absent() -> None:
    for payload in ({**_worst(1.001, 5000.0, 0), "converged": "true"}, _worst(1.001, 5000.0, 0)):
        conn = DiagnosticsConnection([_DiagnosticsRow(9, payload)])

        assert QualityRunner(conn).run_one(_diagnostics_check()).passed is True


# ─── {params.x} thresholds and spec-param binding ────────────────────────────


def test_threshold_placeholder_resolves_from_spec_params() -> None:
    check = {
        "name": "n",
        "check": "SELECT 5",
        "threshold": ">= {params.min_n}",
        "severity": "error",
    }

    ok = QualityRunner(StubConnection(value=5), {"min_n": 3}).run_one(check)
    low = QualityRunner(StubConnection(value=5), {"min_n": 9}).run_one(check)

    assert ok.passed is True
    assert low.passed is False


def test_threshold_placeholder_naming_a_missing_param_fails() -> None:
    check = {
        "name": "n",
        "check": "SELECT 5",
        "threshold": ">= {params.nope}",
        "severity": "error",
    }

    result = QualityRunner(StubConnection(value=5), {"other": 1}).run_one(check)

    assert result.passed is False
    assert "params.nope" in result.message


def test_imputation_gate_follows_the_spec_scale_and_root(tmp_path: Path) -> None:
    import json

    for scale, passed in (("neutral", False), ("published", True)):
        directory = tmp_path / scale
        directory.mkdir()
        gates = [{"name": "g", "passed": passed, "actual": 1, "threshold": "= 1"}]
        (directory / "gate_report.json").write_text(json.dumps({"gates": gates}), encoding="utf-8")
    check = {
        "name": "g",
        "method": "imputation_gate",
        "params": {"gate": "g", "root": "data/imputed", "scale": "neutral"},
        "severity": "error",
    }

    result = QualityRunner(None, {"scale": "published", "imputed_root": str(tmp_path)}).run_one(
        check
    )

    assert result.passed is True


# ─── evaluation_gate method handler ──────────────────────────────────────────


def _write_report(path: Path, run_id: Any, gates: list[dict[str, Any]]) -> None:
    import json

    path.write_text(json.dumps({"model_run_id": run_id, "gates": gates}), encoding="utf-8")


def _evaluation_check(report: Path, gate: str = "held_out_accuracy") -> dict[str, Any]:
    return {
        "name": gate,
        "method": "evaluation_gate",
        "params": {"gate": gate, "report": str(report)},
        "threshold": "> 0.55",
        "severity": "warning",
    }


_ACCURACY_GATE = {
    "name": "held_out_accuracy",
    "passed": True,
    "actual": 0.61,
    "threshold": "> 0.55",
    "message": "ok",
}


def test_evaluation_gate_passes_for_a_current_passing_report(tmp_path: Path) -> None:
    report = tmp_path / "evaluation_report.json"
    _write_report(report, 7, [_ACCURACY_GATE])
    conn = DiagnosticsConnection([_DiagnosticsRow(7, None)])

    result = QualityRunner(conn).run_one(_evaluation_check(report))

    assert result.passed, result.message
    assert result.actual_value == 0.61
    assert conn.savepoints == 1


def test_evaluation_gate_reports_a_failing_gate_with_its_message(tmp_path: Path) -> None:
    report = tmp_path / "evaluation_report.json"
    failing = {**_ACCURACY_GATE, "passed": False, "message": "accuracy 0.500 misses > 0.55"}
    _write_report(report, 7, [failing])

    result = QualityRunner(DiagnosticsConnection([_DiagnosticsRow(7, None)])).run_one(
        _evaluation_check(report)
    )

    assert not result.passed
    assert "accuracy 0.500" in result.message


def test_evaluation_gate_fails_when_the_report_is_missing(tmp_path: Path) -> None:
    result = QualityRunner(None).run_one(_evaluation_check(tmp_path / "absent.json"))

    assert not result.passed
    assert "Run the evaluate stage first" in result.message


def test_evaluation_gate_fails_when_the_gate_is_absent_from_the_report(tmp_path: Path) -> None:
    report = tmp_path / "evaluation_report.json"
    _write_report(report, 7, [_ACCURACY_GATE])

    result = QualityRunner(None).run_one(_evaluation_check(report, gate="calibration"))

    assert not result.passed
    assert "'calibration' is absent" in result.message


def test_evaluation_gate_fails_a_report_for_an_older_run(tmp_path: Path) -> None:
    report = tmp_path / "evaluation_report.json"
    _write_report(report, 7, [_ACCURACY_GATE])
    conn = DiagnosticsConnection([_DiagnosticsRow(9, None)])

    result = QualityRunner(conn).run_one(_evaluation_check(report))

    assert not result.passed
    assert "stale evaluation report: evaluated run 7, latest run 9; re-run evaluate" in (
        result.message
    )


def test_evaluation_gate_fails_a_report_without_a_run_id_when_connected(tmp_path: Path) -> None:
    report = tmp_path / "evaluation_report.json"
    _write_report(report, None, [_ACCURACY_GATE])

    result = QualityRunner(DiagnosticsConnection([_DiagnosticsRow(9, None)])).run_one(
        _evaluation_check(report)
    )

    assert not result.passed
    assert "stale evaluation report" in result.message


def test_evaluation_gate_skips_the_staleness_check_without_a_connection(tmp_path: Path) -> None:
    report = tmp_path / "evaluation_report.json"
    _write_report(report, 7, [_ACCURACY_GATE])

    assert QualityRunner(None).run_one(_evaluation_check(report)).passed


def test_evaluation_gate_does_not_raise_when_the_run_lookup_fails(tmp_path: Path) -> None:
    report = tmp_path / "evaluation_report.json"
    _write_report(report, 7, [_ACCURACY_GATE])
    conn = StubConnection(raises=RuntimeError("connection lost"))

    result = QualityRunner(conn).run_one(_evaluation_check(report))

    assert result.passed, result.message


def test_evaluation_gate_follows_the_spec_report_path(tmp_path: Path) -> None:
    report = tmp_path / "evaluation_report.json"
    _write_report(report, 7, [{**_ACCURACY_GATE, "passed": False}])
    check = _evaluation_check(tmp_path / "elsewhere.json")

    result = QualityRunner(None, {"report_path": str(report)}).run_one(check)

    assert not result.passed


# ─── model_gate method handler ───────────────────────────────────────────────


def _write_model_gate_report(root: Path, run_id: int, passed: bool) -> None:
    directory = root / f"run{run_id}"
    directory.mkdir(parents=True)
    gate = {"name": "exclusion_concentration", "passed": passed, "actual": 0.1}
    gates = [{**gate, "threshold": "< 0.3"}]
    (directory / "gate_report.json").write_text(json.dumps({"gates": gates}), encoding="utf-8")


def _model_gate_check(root: Path, **params: Any) -> dict[str, Any]:
    return {
        "name": "exclusion_concentration",
        "method": "model_gate",
        "params": {"gate": "exclusion_concentration", "root": str(root), **params},
        "severity": "error",
    }


def test_model_gate_default_reads_the_newest_directory_when_there_is_no_connection(
    tmp_path: Path,
) -> None:
    _write_model_gate_report(tmp_path, 2, passed=False)
    _write_model_gate_report(tmp_path, 10, passed=True)

    result = QualityRunner(None).run_one(_model_gate_check(tmp_path))

    assert result.passed, result.message


def test_model_gate_default_reads_the_pooled_run_from_the_database(tmp_path: Path) -> None:
    _write_model_gate_report(tmp_path, 3, passed=True)
    _write_model_gate_report(tmp_path, 10, passed=False)

    result = QualityRunner(StubConnection(value=3)).run_one(_model_gate_check(tmp_path))

    assert result.passed, result.message


def test_model_gate_evaluable_reads_the_gate_report_of_the_evaluable_run(tmp_path: Path) -> None:
    _write_model_gate_report(tmp_path, 7, passed=True)
    _write_model_gate_report(tmp_path, 9, passed=False)

    result = QualityRunner(StubConnection(value=7)).run_one(
        _model_gate_check(tmp_path, run="evaluable")
    )

    assert result.passed, result.message


def test_model_gate_evaluable_fails_a_failing_gate_of_the_evaluable_run(tmp_path: Path) -> None:
    _write_model_gate_report(tmp_path, 7, passed=False)

    result = QualityRunner(StubConnection(value=7)).run_one(
        _model_gate_check(tmp_path, run="evaluable")
    )

    assert not result.passed
    assert result.severity is Severity.ERROR


def test_model_gate_evaluable_fails_without_a_run_and_never_reads_a_higher_directory(
    tmp_path: Path,
) -> None:
    _write_model_gate_report(tmp_path, 9, passed=True)

    result = QualityRunner(StubConnection(value=None)).run_one(
        _model_gate_check(tmp_path, run="evaluable")
    )

    assert not result.passed
    assert "No converged model run" in result.message


def test_model_gate_evaluable_fails_without_a_connection(tmp_path: Path) -> None:
    _write_model_gate_report(tmp_path, 9, passed=True)

    result = QualityRunner(None).run_one(_model_gate_check(tmp_path, run="evaluable"))

    assert not result.passed
    assert "database connection" in result.message


def test_model_gate_evaluable_fails_without_raising_when_the_lookup_fails(tmp_path: Path) -> None:
    _write_model_gate_report(tmp_path, 9, passed=True)
    conn = StubConnection(raises=RuntimeError("connection lost"))

    result = QualityRunner(conn).run_one(_model_gate_check(tmp_path, run="evaluable"))

    assert not result.passed
    assert "RuntimeError" in result.message


def test_model_gate_unknown_run_value_fails_without_raising(tmp_path: Path) -> None:
    _write_model_gate_report(tmp_path, 9, passed=True)

    result = QualityRunner(StubConnection(value=9)).run_one(
        _model_gate_check(tmp_path, run="newest")
    )

    assert not result.passed
    assert "'newest'" in result.message


def _model_gate_spec_checks() -> list[dict[str, Any]]:
    spec = yaml.safe_load((AGENTS_DIR / "report.yaml").read_text(encoding="utf-8"))
    return list(spec["quality_checks"])


def test_report_sql_checks_select_only_evaluable_runs() -> None:
    sql_checks = [c for c in _model_gate_spec_checks() if "method" not in c]
    touching_runs = [c for c in sql_checks if "model_runs" in c["check"]]

    assert touching_runs
    for check in touching_runs:
        assert "estimates_written" in check["check"], check["name"]
        assert "converged" in check["check"], check["name"]
        assert "SELECT MAX(run_id) FROM model_runs)" not in check["check"], check["name"]


def test_report_exclusion_concentration_is_an_evaluable_error_gate() -> None:
    (check,) = [c for c in _model_gate_spec_checks() if c["name"] == "exclusion_concentration"]

    assert check["severity"] == "error"
    assert check["params"]["run"] == "evaluable"


def test_model_gate_root_follows_the_stage_diagnostics_root(tmp_path: Path) -> None:
    given, other = tmp_path / "given", tmp_path / "other"
    _write_model_gate_report(given, 5, passed=True)
    _write_model_gate_report(other, 5, passed=False)
    check = _model_gate_check(other, run="evaluable")

    bound = QualityRunner(StubConnection(value=5), {"diagnostics_root": str(given)}).run_one(check)
    unbound = QualityRunner(StubConnection(value=5), {}).run_one(check)

    assert bound.passed, bound.message
    assert not unbound.passed


def test_model_gate_binding_leaves_the_model_spec_untouched() -> None:
    spec = yaml.safe_load((AGENTS_DIR / "model.yaml").read_text(encoding="utf-8"))

    assert "diagnostics_root" not in (spec.get("params") or {})


# ─── overrides_gate method handler ───────────────────────────────────────────


def _overrides_report(root: Path, count: int = 2, **fields: Any) -> Path:
    """Write an overrides file with ``count`` extract entries and a matching report."""
    entries = [
        {
            "id": f"ov-{n:04d}",
            "kind": "side_polity",
            "target": {"battle": f"b{n}", "side": "s"},
            "value": "France",
            "source": "s",
            "note": "",
            "reviewed": {"by": "lee", "on": "2026-10-17"},
        }
        for n in range(1, count + 1)
    ]
    path = root / "overrides.yaml"
    path.write_text(yaml.safe_dump({"version": 1, "entries": entries}), encoding="utf-8")
    payload = {
        "stage": "extract",
        "file": str(path),
        "file_sha256": hashlib.sha256(path.read_bytes()).hexdigest(),
        "entries": count,
        "entry_ids": [f"ov-{n:04d}" for n in range(1, count + 1)],
        "applied": {"outcome": count, "battle_date": 0, "side_polity": 0},
        "unmatched": [],
        "limited": False,
        **fields,
    }
    (root / "overrides_extract.json").write_text(json.dumps(payload), encoding="utf-8")
    return path


def _overrides_check(root: Path) -> dict[str, Any]:
    return {
        "name": "overrides_applied",
        "method": "overrides_gate",
        "params": {"stage": "extract", "root": str(root)},
        "severity": "error",
    }


def test_overrides_gate_fails_when_the_report_is_missing(tmp_path: Path) -> None:
    result = QualityRunner(None).run_one(_overrides_check(tmp_path))

    assert result.passed is False
    assert "run the extract stage first" in result.message


def test_overrides_gate_fails_on_unreadable_report(tmp_path: Path) -> None:
    (tmp_path / "overrides_extract.json").write_text("{not json", encoding="utf-8")

    assert QualityRunner(None).run_one(_overrides_check(tmp_path)).passed is False


def test_overrides_gate_fails_when_the_report_is_for_another_stage(tmp_path: Path) -> None:
    _overrides_report(tmp_path, stage="resolve")

    result = QualityRunner(None).run_one(_overrides_check(tmp_path))

    assert result.passed is False
    assert "extract" in result.message


def test_overrides_gate_fails_without_a_stage_param(tmp_path: Path) -> None:
    check = _overrides_check(tmp_path)
    del check["params"]["stage"]

    assert QualityRunner(None).run_one(check).passed is False


def test_overrides_gate_fails_on_unmatched_and_lists_them(tmp_path: Path) -> None:
    unmatched = [
        {"id": f"ov-{n:04d}", "kind": "outcome", "reason": f"gone {n}"} for n in range(1, 8)
    ]
    _overrides_report(tmp_path, count=7, applied={"outcome": 0}, unmatched=unmatched)

    result = QualityRunner(None).run_one(_overrides_check(tmp_path))

    assert result.passed is False
    assert "ov-0001: gone 1" in result.message
    assert "ov-0007" not in result.message
    assert "+2 more" in result.message


def test_overrides_gate_passes_unmatched_on_a_limited_run(tmp_path: Path) -> None:
    unmatched = [{"id": "ov-0001", "kind": "outcome", "reason": "not processed"}]
    _overrides_report(
        tmp_path,
        count=1,
        applied={"outcome": 0},
        unmatched=unmatched,
        limited=True,
    )

    result = QualityRunner(None).run_one(_overrides_check(tmp_path))

    assert result.passed is True
    assert "limited" in result.message


def test_overrides_gate_passes_a_clean_report_with_counts(tmp_path: Path) -> None:
    _overrides_report(tmp_path)

    result = QualityRunner(None).run_one(_overrides_check(tmp_path))

    assert result.passed is True
    assert "outcome=2" in result.message


def test_overrides_gate_passes_applied_plus_satisfied_and_shows_the_count(tmp_path: Path) -> None:
    satisfied = [{"id": "ov-0002", "kind": "outcome", "reason": "target already resolved"}]
    _overrides_report(tmp_path, applied={"outcome": 1}, satisfied=satisfied)

    result = QualityRunner(None).run_one(_overrides_check(tmp_path))

    assert result.passed is True
    assert "outcome=1" in result.message
    assert "satisfied (already in place)=1" in result.message


def test_overrides_gate_fails_when_an_entry_is_unmatched_beside_satisfied(tmp_path: Path) -> None:
    satisfied = [{"id": "ov-0001", "kind": "outcome", "reason": "already"}]
    unmatched = [{"id": "ov-0002", "kind": "outcome", "reason": "gone"}]
    _overrides_report(tmp_path, applied={"outcome": 0}, satisfied=satisfied, unmatched=unmatched)

    result = QualityRunner(None).run_one(_overrides_check(tmp_path))

    assert result.passed is False
    assert "ov-0002: gone" in result.message


def test_overrides_gate_fails_when_satisfied_is_not_a_list(tmp_path: Path) -> None:
    _overrides_report(tmp_path, satisfied="nope")

    assert QualityRunner(None).run_one(_overrides_check(tmp_path)).passed is False


def test_overrides_gate_root_follows_processed_root(tmp_path: Path) -> None:
    _overrides_report(tmp_path)

    result = QualityRunner(None, {"processed_root": str(tmp_path)}).run_one(
        _overrides_check(tmp_path / "elsewhere")
    )

    assert result.passed is True


def _gate(root: Path) -> Any:
    return QualityRunner(None).run_one(_overrides_check(root))


def test_overrides_gate_fails_when_the_file_changed_since_the_run(tmp_path: Path) -> None:
    path = _overrides_report(tmp_path)
    path.write_text(path.read_text(encoding="utf-8") + "\n# edited\n", encoding="utf-8")

    result = _gate(tmp_path)

    assert result.passed is False
    assert "changed since" in result.message


def test_overrides_gate_fails_when_the_file_vanished(tmp_path: Path) -> None:
    _overrides_report(tmp_path).unlink()

    assert _gate(tmp_path).passed is False


def test_overrides_gate_fails_when_the_stage_ids_changed(tmp_path: Path) -> None:
    _overrides_report(tmp_path, entry_ids=["ov-0001", "ov-0009"])

    result = _gate(tmp_path)

    assert result.passed is False
    assert "entry ids changed" in result.message


def test_overrides_gate_fails_when_the_file_is_now_invalid(tmp_path: Path) -> None:
    path = _overrides_report(tmp_path)
    path.write_text("version: 2\nentries: []\n", encoding="utf-8")
    report = json.loads((tmp_path / "overrides_extract.json").read_text(encoding="utf-8"))
    report["file_sha256"] = hashlib.sha256(path.read_bytes()).hexdigest()
    (tmp_path / "overrides_extract.json").write_text(json.dumps(report), encoding="utf-8")

    result = _gate(tmp_path)

    assert result.passed is False
    assert "invalid" in result.message


def test_overrides_gate_fails_on_a_count_mismatch(tmp_path: Path) -> None:
    _overrides_report(tmp_path, applied={"outcome": 1, "battle_date": 0, "side_polity": 0})

    result = _gate(tmp_path)

    assert result.passed is False
    assert "accounts for 1 of 2" in result.message


def test_overrides_gate_counts_unmatched_toward_coverage(tmp_path: Path) -> None:
    unmatched = [{"id": "ov-0002", "kind": "side_polity", "reason": "gone"}]
    _overrides_report(
        tmp_path,
        applied={"outcome": 1, "battle_date": 0, "side_polity": 0},
        unmatched=unmatched,
        limited=True,
    )

    assert _gate(tmp_path).passed is True


def test_overrides_gate_limited_run_still_checks_the_hash(tmp_path: Path) -> None:
    path = _overrides_report(tmp_path, limited=True)
    path.write_text("version: 1\nentries: []\n", encoding="utf-8")

    assert _gate(tmp_path).passed is False


@pytest.mark.parametrize("missing", ["unmatched", "applied", "entry_ids", "file_sha256", "file"])
def test_overrides_gate_fails_when_a_key_is_missing(tmp_path: Path, missing: str) -> None:
    _overrides_report(tmp_path)
    report_path = tmp_path / "overrides_extract.json"
    report = json.loads(report_path.read_text(encoding="utf-8"))
    del report[missing]
    report_path.write_text(json.dumps(report), encoding="utf-8")

    assert _gate(tmp_path).passed is False


@pytest.mark.parametrize(
    "fields",
    [
        {"unmatched": "none"},
        {"applied": ["outcome"]},
        {"applied": {"outcome": "2"}},
        {"applied": {"outcome": True, "battle_date": 1}},
        {"entry_ids": "ov-0001"},
        {"entry_ids": [1, 2]},
        {"file_sha256": 7},
        {"file": 3},
    ],
)
def test_overrides_gate_fails_on_malformed_fields(tmp_path: Path, fields: dict[str, Any]) -> None:
    _overrides_report(tmp_path, **fields)

    assert _gate(tmp_path).passed is False


def test_overrides_gate_fails_when_the_report_is_not_a_dict(tmp_path: Path) -> None:
    (tmp_path / "overrides_extract.json").write_text("[1, 2]", encoding="utf-8")

    assert _gate(tmp_path).passed is False


def test_overrides_gate_passes_for_an_absent_file_with_a_null_hash(tmp_path: Path) -> None:
    _overrides_report(
        tmp_path,
        count=0,
        file=str(tmp_path / "absent.yaml"),
        file_sha256=None,
        applied={"outcome": 0, "battle_date": 0, "side_polity": 0},
    )

    assert _gate(tmp_path).passed is True


def test_a_real_report_round_trips_through_the_gate_and_clear_removes_it(tmp_path: Path) -> None:
    from pipeline.overrides import OverrideReport, clear_report, load_overrides

    path = _overrides_report(tmp_path)
    loaded = load_overrides(path)
    report = OverrideReport("extract", loaded)
    for entry in loaded.for_stage("extract"):
        report.applied(entry)
    report.write(tmp_path)

    assert _gate(tmp_path).passed is True
    clear_report("extract", tmp_path)
    assert _gate(tmp_path).passed is False
