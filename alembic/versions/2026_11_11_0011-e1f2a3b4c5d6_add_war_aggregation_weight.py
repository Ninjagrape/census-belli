"""add battle_war_details.aggregation_weight

Revision ID: e1f2a3b4c5d6
Revises: d0e1f2a3b4c5
Create Date: 2026-11-11

Density weight a_e applied to the entry's war_contribution when the model
stage sums a general's total WAR (handover-log 43). NULL on runs written before
this column existed means weight 1.

The same change is in config/schema.sql, because the integration fixtures build
their database from that file and never run Alembic; the statements are guarded
so they are a no-op on a database created from the updated baseline.
"""

from __future__ import annotations

from alembic import op

revision = "e1f2a3b4c5d6"
down_revision = "d0e1f2a3b4c5"
branch_labels = None
depends_on = None


def upgrade() -> None:
    """Add the nullable weight column."""
    op.execute(
        "ALTER TABLE battle_war_details ADD COLUMN IF NOT EXISTS aggregation_weight "
        "DOUBLE PRECISION"
    )


def downgrade() -> None:
    """Drop the weight column."""
    op.execute("ALTER TABLE battle_war_details DROP COLUMN IF EXISTS aggregation_weight")
