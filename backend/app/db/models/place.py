"""`places` table.

Persists the normalized `Place` domain model (see `app.domain.place`). Rows
are written by `PlaceService` when a place is resolved or explicitly
selected -- transient search results are not persisted, only the places a
user actually acts on.
"""

from __future__ import annotations

import uuid

from sqlalchemy import Enum as SAEnum
from sqlalchemy import Float, Index, Integer, String
from sqlalchemy.orm import Mapped, mapped_column

from app.db.base import Base
from app.db.models.mixins import TimestampMixin
from app.db.types import GUID, PortableJSON, StringList
from app.domain.enums import IndoorOutdoor


class PlaceModel(TimestampMixin, Base):
    __tablename__ = "places"

    id: Mapped[uuid.UUID] = mapped_column(GUID, primary_key=True, default=uuid.uuid4)
    provider: Mapped[str] = mapped_column(String(50), nullable=False)
    provider_place_id: Mapped[str] = mapped_column(String(255), nullable=False)
    name: Mapped[str] = mapped_column(String(255), nullable=False)
    latitude: Mapped[float] = mapped_column(Float, nullable=False)
    longitude: Mapped[float] = mapped_column(Float, nullable=False)
    address: Mapped[str | None] = mapped_column(String(500), nullable=True)
    categories: Mapped[list[str]] = mapped_column(StringList(), nullable=False, default=list)
    rating: Mapped[float | None] = mapped_column(Float, nullable=True)
    popularity: Mapped[float | None] = mapped_column(Float, nullable=True)
    price_level: Mapped[int | None] = mapped_column(Integer, nullable=True)
    estimated_visit_duration_minutes: Mapped[int | None] = mapped_column(Integer, nullable=True)
    indoor_outdoor: Mapped[IndoorOutdoor] = mapped_column(
        SAEnum(IndoorOutdoor, name="indoor_outdoor_enum"),
        nullable=False,
        default=IndoorOutdoor.OUTDOOR,
    )
    accessibility: Mapped[dict] = mapped_column(PortableJSON(), nullable=False, default=dict)
    opening_hours: Mapped[dict | None] = mapped_column(PortableJSON(), nullable=True)
    extra_metadata: Mapped[dict] = mapped_column(
        "metadata", PortableJSON(), nullable=False, default=dict
    )

    __table_args__ = (
        Index("uq_places_provider_place", "provider", "provider_place_id", unique=True),
        Index("ix_places_name", "name"),
        Index("ix_places_coordinates", "latitude", "longitude"),
        # GIN index on categories is created in the Alembic migration for
        # PostgreSQL only -- omitted here so SQLite test create_all stays clean.
    )

    def __repr__(self) -> str:  # pragma: no cover - debugging aid only
        return f"<PlaceModel id={self.id} name={self.name!r}>"
