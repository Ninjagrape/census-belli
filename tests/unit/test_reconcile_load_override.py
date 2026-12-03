"""An override the loader's per-row rules would drop is a curation error."""

from __future__ import annotations

from typing import Any

import pytest

from pipeline.reconcilers.claims import merge_range_pairs
from pipeline.reconcilers.load import DEFAULT_MIN_PLAUSIBLE_TROOPS, _build_troop_reports
from pipeline.reconcilers.records import ReconcileCounts


class _Rows:
    def __init__(self, rows: list[tuple[Any, ...]]) -> None:
        self._rows = rows

    def fetchall(self) -> list[tuple[Any, ...]]:
        return self._rows


class _FakeConn:
    def __init__(self, rows: list[tuple[Any, ...]]) -> None:
        self._rows = rows

    def execute(self, _statement: Any) -> _Rows:
        return _Rows(self._rows)


def _row(url: str, *, branch: str = "total", scope: str | None = "army") -> tuple[Any, ...]:
    return (
        1, 7, 3, 9, "manual_entry", url, branch, 50_000.0, scope, True, False, False, "", -200,
        "field",
    )  # fmt: skip


def test_an_override_the_row_rules_would_drop_raises_naming_url_side_and_reason() -> None:
    conn = _FakeConn([_row("override:ov-0042", branch="naval")])

    with pytest.raises(ValueError, match=r"override:ov-0042.*side 7.*naval"):
        _build_troop_reports(
            conn,
            ReconcileCounts(),
            min_plausible_troops=DEFAULT_MIN_PLAUSIBLE_TROOPS,
        )


def test_an_ordinary_dropped_row_is_still_dropped_quietly() -> None:
    counts = ReconcileCounts()
    conn = _FakeConn([_row("https://example/x", branch="naval")])

    assert _build_troop_reports(conn, counts, min_plausible_troops=100.0) == []
    assert counts.excluded_naval == 1


def _bound_row(url: str, *, lower: bool, upper: bool, context: str) -> tuple[Any, ...]:
    return (
        1, 7, 3, 9, "manual_entry", url, "total", 11_200.0, "engaged", True, upper, lower, context,
        -46, "field",
    )  # fmt: skip


def test_an_override_floor_is_a_derived_partial_floor_not_stated_or_point() -> None:
    conn = _FakeConn(
        [
            _bound_row(
                "override:ov-0042", lower=True, upper=False, context="11,200 (modern estimates)"
            )
        ]
    )

    (report,) = _build_troop_reports(conn, ReconcileCounts(), min_plausible_troops=100.0)

    assert report.is_lower_bound and not report.is_upper_bound
    assert report.bound_kind == "derived_partial"


def test_a_stated_floor_from_an_ordinary_source_stays_stated() -> None:
    conn = _FakeConn(
        [_bound_row("https://example/x", lower=True, upper=False, context="at least 11,200")]
    )

    (report,) = _build_troop_reports(conn, ReconcileCounts(), min_plausible_troops=100.0)

    assert report.bound_kind == "stated"


def test_an_override_range_row_keeps_the_context_rule() -> None:
    conn = _FakeConn(
        [_bound_row("override:ov-0042", lower=False, upper=True, context="1 (modern estimates)")]
    )

    (report,) = _build_troop_reports(conn, ReconcileCounts(), min_plausible_troops=100.0)

    assert report.bound_kind == "stated"


def test_an_override_range_merges_into_one_point_with_no_floor() -> None:
    url = "override:ov-0043"
    conn = _FakeConn(
        [
            (1, 7, 3, 9, "manual_entry", url, "total", 914_000.0, "engaged", True, False, True,
             "", -46, "field"),  # fmt: skip
            (2, 7, 3, 9, "manual_entry", url, "total", 1_067_500.0, "engaged", True, True, False,
             "", -46, "field"),  # fmt: skip
        ]
    )
    loaded = _build_troop_reports(conn, ReconcileCounts(), min_plausible_troops=100.0)

    merged, n_ranges, n_degenerate = merge_range_pairs(loaded)

    assert (n_ranges, n_degenerate) == (1, 0)
    (point,) = merged
    assert not point.is_lower_bound and not point.is_upper_bound
    assert all(not r.is_lower_bound for r in merged)


def test_an_override_lone_floor_is_counted_as_override_floor_not_derived() -> None:
    counts = ReconcileCounts()
    conn = _FakeConn(
        [
            _bound_row(
                "override:ov-0042", lower=True, upper=False, context="11,200 (modern estimates)"
            )
        ]
    )

    _build_troop_reports(conn, counts, min_plausible_troops=100.0)

    assert counts.override_floor == 1
    assert counts.derived_partial_floor == 0


def test_an_override_range_low_row_is_not_counted_as_override_floor() -> None:
    counts = ReconcileCounts()
    url = "override:ov-0043"
    conn = _FakeConn(
        [
            (1, 7, 3, 9, "manual_entry", url, "total", 914_000.0, "engaged", True, False, True,
             "", -46, "field"),  # fmt: skip
            (2, 7, 3, 9, "manual_entry", url, "total", 1_067_500.0, "engaged", True, True, False,
             "", -46, "field"),  # fmt: skip
        ]
    )

    _build_troop_reports(conn, counts, min_plausible_troops=100.0)

    assert counts.override_floor == 0
