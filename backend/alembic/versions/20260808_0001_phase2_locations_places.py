"""Phase 2: locations and places tables.

Revision ID: 20260808_0001
Revises:
Create Date: 2026-08-08
"""

from __future__ import annotations

from collections.abc import Sequence

import sqlalchemy as sa
from sqlalchemy.dialects import postgresql

from alembic import op

revision: str = "20260808_0001"
down_revision: str | None = None
branch_labels: Sequence[str] | str | None = None
depends_on: Sequence[str] | str | None = None


def upgrade() -> None:
    location_source_enum = postgresql.ENUM(
        "SEARCH",
        "MANUAL",
        "MAP_SELECTION",
        "GOOGLE_MAPS_URL",
        "COORDINATES",
        name="location_source_enum",
        create_type=False,
    )
    indoor_outdoor_enum = postgresql.ENUM(
        "INDOOR",
        "OUTDOOR",
        "MIXED",
        name="indoor_outdoor_enum",
        create_type=False,
    )

    bind = op.get_bind()
    location_source_enum.create(bind, checkfirst=True)
    indoor_outdoor_enum.create(bind, checkfirst=True)

    op.create_table(
        "locations",
        sa.Column("id", postgresql.UUID(as_uuid=True), primary_key=True, nullable=False),
        sa.Column("name", sa.String(length=255), nullable=False),
        sa.Column("latitude", sa.Float(), nullable=False),
        sa.Column("longitude", sa.Float(), nullable=False),
        sa.Column("address", sa.String(length=500), nullable=True),
        sa.Column("provider", sa.String(length=50), nullable=False),
        sa.Column("provider_place_id", sa.String(length=255), nullable=True),
        sa.Column("source", location_source_enum, nullable=False),
        sa.Column(
            "created_at",
            sa.DateTime(timezone=True),
            server_default=sa.text("now()"),
            nullable=False,
        ),
        sa.Column(
            "updated_at",
            sa.DateTime(timezone=True),
            server_default=sa.text("now()"),
            nullable=False,
        ),
    )
    op.create_index("ix_locations_name", "locations", ["name"])
    op.create_index("ix_locations_coordinates", "locations", ["latitude", "longitude"])
    op.create_index(
        "uq_locations_provider_place",
        "locations",
        ["provider", "provider_place_id"],
        unique=True,
        postgresql_where=sa.text("provider_place_id IS NOT NULL"),
    )

    op.create_table(
        "places",
        sa.Column("id", postgresql.UUID(as_uuid=True), primary_key=True, nullable=False),
        sa.Column("provider", sa.String(length=50), nullable=False),
        sa.Column("provider_place_id", sa.String(length=255), nullable=False),
        sa.Column("name", sa.String(length=255), nullable=False),
        sa.Column("latitude", sa.Float(), nullable=False),
        sa.Column("longitude", sa.Float(), nullable=False),
        sa.Column("address", sa.String(length=500), nullable=True),
        sa.Column("categories", postgresql.JSONB(), nullable=False),
        sa.Column("rating", sa.Float(), nullable=True),
        sa.Column("popularity", sa.Float(), nullable=True),
        sa.Column("price_level", sa.Integer(), nullable=True),
        sa.Column("estimated_visit_duration_minutes", sa.Integer(), nullable=True),
        sa.Column("indoor_outdoor", indoor_outdoor_enum, nullable=False),
        sa.Column("accessibility", postgresql.JSONB(), nullable=False),
        sa.Column("opening_hours", postgresql.JSONB(), nullable=True),
        sa.Column("metadata", postgresql.JSONB(), nullable=False),
        sa.Column(
            "created_at",
            sa.DateTime(timezone=True),
            server_default=sa.text("now()"),
            nullable=False,
        ),
        sa.Column(
            "updated_at",
            sa.DateTime(timezone=True),
            server_default=sa.text("now()"),
            nullable=False,
        ),
    )
    op.create_index(
        "uq_places_provider_place",
        "places",
        ["provider", "provider_place_id"],
        unique=True,
    )
    op.create_index("ix_places_name", "places", ["name"])
    op.create_index("ix_places_coordinates", "places", ["latitude", "longitude"])
    op.create_index(
        "ix_places_categories_gin",
        "places",
        ["categories"],
        postgresql_using="gin",
    )


def downgrade() -> None:
    op.drop_index("ix_places_categories_gin", table_name="places")
    op.drop_index("ix_places_coordinates", table_name="places")
    op.drop_index("ix_places_name", table_name="places")
    op.drop_index("uq_places_provider_place", table_name="places")
    op.drop_table("places")

    op.drop_index("uq_locations_provider_place", table_name="locations")
    op.drop_index("ix_locations_coordinates", table_name="locations")
    op.drop_index("ix_locations_name", table_name="locations")
    op.drop_table("locations")

    bind = op.get_bind()
    sa.Enum(name="indoor_outdoor_enum").drop(bind, checkfirst=True)
    sa.Enum(name="location_source_enum").drop(bind, checkfirst=True)
