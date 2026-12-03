"""missing_data_log keeps one current row per side and field across runs.

Runs the stores' real statements on in-memory SQLite (the tables are plain
there; the enum and regexp pieces of the impute UPDATE are simulated by hand).
"""

from __future__ import annotations

import re
import sqlite3
from collections.abc import Iterator

import pytest
import structlog
from sqlalchemy import create_engine, event, text
from sqlalchemy.engine import Connection

from pipeline.extractors.store import _CLEAR_MISSING, _INSERT_MISSING
from pipeline.imputers.load import load_mnar_side_ids
from pipeline.imputers.store import _UPDATE as _IMPUTE_UPDATE
from pipeline.imputers.store import _note
from pipeline.reconcilers.load import _CLEAR_RECONCILE_LOG

_DDL = """
CREATE TABLE missing_data_log (
    log_id INTEGER PRIMARY KEY AUTOINCREMENT,
    battle_id INTEGER NOT NULL,
    side_id INTEGER,
    field_name TEXT NOT NULL,
    missingness_class TEXT NOT NULL DEFAULT 'unclassified',
    was_imputed BOOLEAN NOT NULL DEFAULT FALSE,
    imputed_value REAL,
    imputed_lo REAL,
    imputed_hi REAL,
    imputation_method TEXT,
    notes TEXT
)
"""


@pytest.fixture
def conn() -> Iterator[Connection]:
    engine = create_engine("sqlite:///:memory:")

    @event.listens_for(engine, "connect")
    def _register(dbapi: sqlite3.Connection, _record: object) -> None:
        # Postgres functions the impute UPDATE uses; SQLite has no regexp_replace.
        dbapi.create_function(
            "regexp_replace", 3, lambda v, pat, rep: re.sub(pat, rep, v) if v is not None else None
        )
        dbapi.create_function(
            "concat_ws",
            3,
            lambda sep, a, b: sep.join(p for p in (a, b) if p is not None),
        )

    with engine.begin() as connection:
        connection.execute(text(_DDL))
        yield connection


def _run(conn: Connection, missingness: str) -> None:
    """One extract -> classify -> impute pass over battle 1, side 10."""
    conn.execute(_CLEAR_MISSING, {"battle_id": 1})
    conn.execute(
        _INSERT_MISSING,
        {"battle_id": 1, "side_id": 10, "field_name": "troop_total", "notes": "extract: gap"},
    )
    conn.execute(
        text("UPDATE missing_data_log SET missingness_class = :c WHERE side_id = 10"),
        {"c": missingness},
    )
    conn.execute(
        text(
            "UPDATE missing_data_log SET was_imputed = TRUE, imputed_value = 1.5 WHERE side_id = 10"
        )
    )


def test_two_consecutive_runs_leave_one_row_per_side_and_field(conn: Connection) -> None:
    _run(conn, "mnar")
    _run(conn, "mar")

    rows = conn.execute(text("SELECT missingness_class, was_imputed FROM missing_data_log"))
    assert [tuple(r) for r in rows] == [("mar", 1)]


def test_a_side_whose_latest_row_is_mar_is_not_mnar(conn: Connection) -> None:
    # An old database: a stale mnar copy sits beside the current mar one.
    for cls in ("mnar", "mnar", "mar"):
        conn.execute(
            text(
                "INSERT INTO missing_data_log (battle_id, side_id, field_name, missingness_class)"
                " VALUES (1, 10, 'troop_total', :c)"
            ),
            {"c": cls},
        )

    assert load_mnar_side_ids(conn) == set()


def test_a_side_whose_latest_row_is_mnar_is_mnar(conn: Connection) -> None:
    for side, classes in ((10, ("mar", "mnar")), (11, ("mnar", "mar")), (12, ("mnar",))):
        for cls in classes:
            conn.execute(
                text(
                    "INSERT INTO missing_data_log (battle_id, side_id, field_name,"
                    " missingness_class) VALUES (1, :s, 'troop_total', :c)"
                ),
                {"s": side, "c": cls},
            )

    assert load_mnar_side_ids(conn) == {10, 12}


def _impute(conn: Connection, note: str) -> None:
    conn.execute(
        _IMPUTE_UPDATE,
        {"side_id": 10, "method": "m", "value": 1.0, "lo": 0.5, "hi": 2.0, "note": note},
    )


def _insert_reconcile_row(conn: Connection) -> None:
    conn.execute(
        text(
            "INSERT INTO missing_data_log (battle_id, side_id, field_name, notes)"
            " VALUES (1, 10, 'troop_total', 'reconcile: estimate withheld (run 7)')"
        )
    )


def test_a_reconcile_row_survives_impute_and_a_reconcile_rerun_as_one_row(
    conn: Connection,
) -> None:
    _insert_reconcile_row(conn)
    _impute(conn, _note("neutral", 20))
    _impute(conn, _note("neutral", 20))  # an impute rerun replaces, not stacks

    notes = conn.execute(text("SELECT notes FROM missing_data_log")).scalar_one()
    assert notes.startswith("reconcile: estimate withheld")
    assert notes.count("imputed_scale=") == 1

    conn.execute(_CLEAR_RECONCILE_LOG, {"field_name": "troop_total"})
    _insert_reconcile_row(conn)

    rows = conn.execute(text("SELECT was_imputed, notes FROM missing_data_log")).fetchall()
    assert len(rows) == 1
    assert rows[0][1] == "reconcile: estimate withheld (run 7)"


def test_impute_strips_a_legacy_leading_note_when_it_appends(conn: Connection) -> None:
    conn.execute(
        text(
            "INSERT INTO missing_data_log (battle_id, side_id, field_name, notes)"
            " VALUES (1, 10, 'troop_total', 'imputed_scale=neutral (old); extract: gap')"
        )
    )

    _impute(conn, _note("neutral", 20))

    notes = conn.execute(text("SELECT notes FROM missing_data_log")).scalar_one()
    assert notes.startswith("extract: gap; imputed_scale=neutral")
    assert notes.count("imputed_scale=") == 1


def test_an_unclassified_latest_row_over_an_older_mnar_row_is_not_mnar_and_warns(
    conn: Connection,
) -> None:
    for cls in ("mnar", "unclassified"):
        conn.execute(
            text(
                "INSERT INTO missing_data_log (battle_id, side_id, field_name, missingness_class)"
                " VALUES (1, 10, 'troop_total', :c)"
            ),
            {"c": cls},
        )

    with structlog.testing.capture_logs() as logs:
        result = load_mnar_side_ids(conn)

    assert result == set()
    events = {e["event"]: e for e in logs}
    assert events["impute_mnar_latest_row_unclassified"]["example_side_ids"] == [10]
    assert events["impute_mnar_sides_with_several_troop_rows"]["sides"] == 1
    assert all(e["log_level"] == "warning" for e in logs)


def test_a_clean_log_raises_no_mnar_warning(conn: Connection) -> None:
    conn.execute(
        text(
            "INSERT INTO missing_data_log (battle_id, side_id, field_name, missingness_class)"
            " VALUES (1, 10, 'troop_total', 'mnar')"
        )
    )

    with structlog.testing.capture_logs() as logs:
        assert load_mnar_side_ids(conn) == {10}

    assert logs == []
