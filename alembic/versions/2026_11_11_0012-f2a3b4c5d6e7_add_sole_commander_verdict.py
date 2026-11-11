"""add battle_commanders.sole_commander_verdict

Revision ID: f2a3b4c5d6e7
Revises: e1f2a3b4c5d6
Create Date: 2026-11-11

The classify stage's answer to "did the sole listed commander direct this
side's forces" (handover-log 44). NULL means the question was not answered
(offline cache miss, failure, or the side is not a single-commander side).

The same change is in config/schema.sql, because the integration fixtures build
their database from that file and never run Alembic; the statement is guarded
so it is a no-op on a database created from the updated baseline.
"""

from __future__ import annotations

from alembic import op

revision = "f2a3b4c5d6e7"
down_revision = "e1f2a3b4c5d6"
branch_labels = None
depends_on = None


def upgrade() -> None:
    """Add the nullable verdict column with its value check."""
    op.execute(
        "ALTER TABLE battle_commanders ADD COLUMN IF NOT EXISTS sole_commander_verdict TEXT "
        "CHECK (sole_commander_verdict IN ('directed', 'unclear', 'superior_not_directing'))"
    )


def downgrade() -> None:
    """Drop the verdict column (and its check with it)."""
    op.execute("ALTER TABLE battle_commanders DROP COLUMN IF EXISTS sole_commander_verdict")
