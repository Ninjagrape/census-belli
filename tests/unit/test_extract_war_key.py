"""Unit tests for matching war names by key, and the store lookup built on it."""

from __future__ import annotations

from typing import Any

import pytest

from pipeline.extractors import store
from pipeline.extractors.wars import war_name_key

DUPLICATE_PAIRS = [
    ("Arab–Byzantine wars", "Arab–Byzantine Wars"),
    ("Arab–Byzantine wars", "Byzantine-Arab Wars"),
    ("Arab–Byzantine wars", "Byzantine–Arab Wars"),
    ("Axis–Soviet War", "Axis-Soviet War"),
    ("Caesar's civil war", "Caesar's Civil War"),
    ("Japanese invasions of Korea (1592–1598)", "Japanese invasions of Korea (1592-1598)"),
]


@pytest.mark.parametrize(("left", "right"), DUPLICATE_PAIRS)
def test_war_name_key_equal_for_spelling_variants(left: str, right: str) -> None:
    assert war_name_key(left) == war_name_key(right)


def test_war_name_key_maps_reversed_byzantine_name_to_canonical_key() -> None:
    assert war_name_key("Byzantine-Arab Wars") == war_name_key("Arab-Byzantine wars")


def test_war_name_key_folds_minus_nonbreaking_hyphen_and_em_dash() -> None:
    assert war_name_key("Axis−Soviet War") == war_name_key("Axis-Soviet War")
    assert war_name_key("Axis‑Soviet War") == war_name_key("Axis-Soviet War")
    assert war_name_key("Axis—Soviet War") == war_name_key("Axis-Soviet War")


def test_war_name_key_collapses_and_strips_whitespace() -> None:
    assert war_name_key("  Caesar's   civil  war ") == war_name_key("Caesar's civil war")


def test_war_name_key_distinct_wars_stay_distinct() -> None:
    assert war_name_key("Napoleonic Wars") != war_name_key("French Revolutionary Wars")


class _Result:
    def __init__(self, rows: list[tuple[Any, ...]]) -> None:
        self._rows = rows

    def fetchall(self) -> list[tuple[Any, ...]]:
        return self._rows

    def fetchone(self) -> tuple[Any, ...] | None:
        return self._rows[0] if self._rows else None


class _WarConn:
    """Serves the wars listing and records inserts, without a database."""

    def __init__(self, wars: list[tuple[int, str]]) -> None:
        self._wars = wars
        self.inserted: list[str] = []

    def execute(self, stmt: Any, params: dict[str, Any] | None = None) -> _Result:
        if stmt is store._LIST_WARS:
            return _Result(list(self._wars))
        if stmt is store._INSERT_WAR:
            assert params is not None
            self.inserted.append(params["name"])
            next_id = max((war_id for war_id, _ in self._wars), default=0) + 1
            self._wars.append((next_id, params["name"]))
            return _Result([(next_id,)])
        raise AssertionError(f"unexpected statement {stmt!r}")


def test_store_lookup_returns_lower_id_for_case_and_dash_variant() -> None:
    conn = _WarConn([(27, "Arab–Byzantine wars"), (28, "Arab–Byzantine Wars")])
    assert store._find_or_insert_war(conn, "Byzantine-Arab Wars") == 27
    assert conn.inserted == []


def test_store_lookup_inserts_name_as_given_when_no_key_matches() -> None:
    conn = _WarConn([(1, "Napoleonic Wars")])
    war_id = store._find_or_insert_war(conn, "French Revolutionary Wars")
    assert war_id == 2
    assert conn.inserted == ["French Revolutionary Wars"]
