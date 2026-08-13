"""Location API DTOs."""

from __future__ import annotations

import uuid

from pydantic import BaseModel, Field

from app.domain.enums import LocationSource, ProviderName
from app.domain.location import Location


class LocationResolveRequest(BaseModel):
    query: str = Field(..., min_length=1, max_length=500, examples=["Chennai"])


class LocationResponse(BaseModel):
    id: uuid.UUID
    name: str
    latitude: float
    longitude: float
    address: str | None
    provider: ProviderName
    provider_place_id: str | None
    source: LocationSource

    @classmethod
    def from_domain(cls, location: Location) -> LocationResponse:
        return cls(
            id=location.id,
            name=location.name,
            latitude=location.latitude,
            longitude=location.longitude,
            address=location.address,
            provider=location.provider,
            provider_place_id=location.provider_place_id,
            source=location.source,
        )
