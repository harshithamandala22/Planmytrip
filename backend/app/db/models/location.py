"""`locations` table.

Persists the normalized `Location` domain model (see `app.domain.location`).
Rows are written by `LocationService` when a location is resolved -- ad hoc
lookups that are never resolved are not persisted.
"""

from __future__ import annotations

import uuid

from sqlalchemy import Enum as SAEnum
from sqlalchemy import Float, Index, String
from sqlalchemy.orm import Mapped, mapped_column

from app.db.base import Base
from app.db.models.mixins import TimestampMixin
from app.db.types import GUID
from app.domain.enums import LocationSource


class LocationModel(TimestampMixin, Base):
    __tablename__ = "locations"

    id: Mapped[uuid.UUID] = mapped_column(GUID, primary_key=True, default=uuid.uuid4)
    name: Mapped[str] = mapped_column(String(255), nullable=False)
    latitude: Mapped[float] = mapped_column(Float, nullable=False)
    longitude: Mapped[float] = mapped_column(Float, nullable=False)
    address: Mapped[str | None] = mapped_column(String(500), nullable=True)
    provider: Mapped[str] = mapped_column(String(50), nullable=False)
    provider_place_id: Mapped[str | None] = mapped_column(String(255), nullable=True)
    source: Mapped[LocationSource] = mapped_column(
        SAEnum(LocationSource, name="location_source_enum"),
        nullable=False,
        default=LocationSource.SEARCH,
    )

    __table_args__ = (
        Index("ix_locations_name", "name"),
        Index("ix_locations_coordinates", "latitude", "longitude"),
        Index(
            "uq_locations_provider_place",
            "provider",
            "provider_place_id",
            unique=True,
            postgresql_where=provider_place_id.isnot(None),
            sqlite_where=provider_place_id.isnot(None),
        ),
    )

    def __repr__(self) -> str:  # pragma: no cover - debugging aid only
        return f"<LocationModel id={self.id} name={self.name!r}>"
