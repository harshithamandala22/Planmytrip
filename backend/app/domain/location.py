"""The normalized `Location` domain model.

Per the product spec, the rest of the application must depend on this model
-- never on a provider-specific response shape. Any `LocationProvider`
implementation (demo, Google, ...) normalizes into this exact structure.
"""

from __future__ import annotations

import uuid
from datetime import datetime

from pydantic import BaseModel, Field

from app.domain.enums import LocationSource, ProviderName

# Fixed namespace so `uuid.uuid5` produces stable IDs across process
# restarts for the same (provider, provider_place_id) pair -- required for
# demo-mode determinism and for idempotent upserts.
_LOCATION_ID_NAMESPACE = uuid.UUID("6f9d1a1e-6b0a-4b7a-9b0d-1a6f5e9c2b3a")


def compute_location_id(provider: ProviderName, provider_place_id: str) -> uuid.UUID:
    return uuid.uuid5(_LOCATION_ID_NAMESPACE, f"{provider.value}:{provider_place_id}")


class Location(BaseModel):
    """A normalized, provider-agnostic location.

    This intentionally stays generic (destination-level or arbitrary
    point-of-interest) -- richer place attributes (rating, categories,
    opening hours, ...) belong to `Place`, not here.
    """

    id: uuid.UUID
    name: str
    latitude: float = Field(ge=-90, le=90)
    longitude: float = Field(ge=-180, le=180)
    address: str | None = None
    provider: ProviderName
    provider_place_id: str | None = None
    source: LocationSource = LocationSource.SEARCH

    model_config = {"frozen": True}


class LocationCreate(BaseModel):
    """Fields needed to construct a `Location` before an id is assigned."""

    name: str
    latitude: float = Field(ge=-90, le=90)
    longitude: float = Field(ge=-180, le=180)
    address: str | None = None
    provider: ProviderName
    provider_place_id: str | None = None
    source: LocationSource = LocationSource.SEARCH

    def to_location(self) -> Location:
        provider_key = self.provider_place_id or self.name.strip().lower()
        return Location(
            id=compute_location_id(self.provider, provider_key),
            name=self.name,
            latitude=self.latitude,
            longitude=self.longitude,
            address=self.address,
            provider=self.provider,
            provider_place_id=self.provider_place_id,
            source=self.source,
        )


class LocationRecord(Location):
    """A `Location` as persisted, including storage metadata."""

    created_at: datetime
    updated_at: datetime
