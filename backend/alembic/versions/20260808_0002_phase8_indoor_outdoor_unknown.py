"""Add UNKNOWN to indoor_outdoor_enum (Phase 8).

Revision ID: 20260808_0002
Revises: 20260808_0001
Create Date: 2026-08-08
"""

from __future__ import annotations

from collections.abc import Sequence

import sqlalchemy as sa
from alembic import op

revision: str = "20260808_0002"
down_revision: str | None = "20260808_0001"
branch_labels: str | Sequence[str] | None = None
depends_on: str | Sequence[str] | None = None


def upgrade() -> None:
    bind = op.get_bind()
    if bind.dialect.name == "postgresql":
        op.execute(
            sa.text(
                "ALTER TYPE indoor_outdoor_enum ADD VALUE IF NOT EXISTS 'UNKNOWN'"
            )
        )


def downgrade() -> None:
    # PostgreSQL cannot easily remove enum values; leave as no-op.
    pass
