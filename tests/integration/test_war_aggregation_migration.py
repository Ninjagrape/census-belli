"""Migration e1f2a3b4c5d6: battle_war_details.aggregation_weight up and down, on a scratch DB.

Written, not run in the worktree: it needs ``DATABASE_URL`` pointing at a test
database and rebuilds that schema, so only one integration suite may run at a time.
"""

from __future__ import annotations

from collections.abc import Iterator

import pytest
from alembic.config import Config
from sqlalchemy import text
from sqlalchemy.engine import Engine

from alembic import command
from pipeline.db import DatabaseConfigError, apply_schema, database_url, get_engine

REVISION = "e1f2a3b4c5d6"
PREVIOUS = "d0e1f2a3b4c5"
_COLUMN = (
    "SELECT is_nullable, data_type FROM information_schema.columns "
    "WHERE table_name = 'battle_war_details' AND column_name = 'aggregation_weight'"
)


def _available() -> tuple[bool, str]:
    try:
        engine = get_engine(database_url(), pool_pre_ping=False)
        with engine.connect() as probe:
            probe.execute(text("SELECT 1"))
        engine.dispose()
    except DatabaseConfigError as exc:
        return False, str(exc)
    except Exception as exc:
        return False, f"cannot connect: {type(exc).__name__}: {exc}"
    return True, ""


_AVAILABLE, _REASON = _available()

pytestmark = [
    pytest.mark.integration,
    pytest.mark.skipif(not _AVAILABLE, reason=f"No database available ({_REASON})."),
]


@pytest.fixture
def engine() -> Iterator[Engine]:
    eng = get_engine()
    name = (eng.url.database or "").lower()
    if "corpus" in name or not any(token in name for token in ("test", "general_war")):
        eng.dispose()
        pytest.fail(f"Refusing to reset database {name!r}: not a test database.")
    apply_schema(eng, drop_existing=True)
    yield eng
    eng.dispose()


def _column(engine: Engine) -> tuple[str, str] | None:
    with engine.connect() as conn:
        row = conn.execute(text(_COLUMN)).fetchone()
    return None if row is None else (str(row[0]), str(row[1]))


def test_baseline_schema_has_the_nullable_weight_column(engine: Engine) -> None:
    assert _column(engine) == ("YES", "double precision")


def test_migration_downgrades_and_upgrades_the_column(engine: Engine) -> None:
    cfg = Config("alembic.ini")
    command.stamp(cfg, REVISION)

    command.downgrade(cfg, PREVIOUS)
    assert _column(engine) is None

    command.upgrade(cfg, REVISION)
    assert _column(engine) == ("YES", "double precision")
    # Guarded: a second upgrade on a database that already has the column is a no-op.
    command.downgrade(cfg, PREVIOUS)
    command.upgrade(cfg, "head")
    assert _column(engine) == ("YES", "double precision")
