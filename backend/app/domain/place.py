"""The normalized `Place` domain model and place-priority selection.

Every `PlaceProvider` implementation normalizes into this exact structure so
that downstream code -- services, persistence, and eventually the
optimization engine -- never depends on a provider-specific shape (Google
Places fields, demo fixture fields, etc.).
"""

from __future__ import annotations

import uuid
from datetime import datetime

from pydantic import BaseModel, Field

from app.domain.enums import IndoorOutdoor, PlacePriority, ProviderName
from app.domain.opening_hours import OpeningHours

# Fixed namespace so `uuid.uuid5` produces stable IDs across process
# restarts for the same (provider, provider_place_id) pair -- this is what
# makes demo-mode results deterministic and DB upserts idempotent.
_PLACE_ID_NAMESPACE = uuid.UUID("2c8f6e3a-4d5b-4a1e-9c7f-8b2a6d4e1f0c")


def compute_place_id(provider: ProviderName, provider_place_id: str) -> uuid.UUID:
    return uuid.uuid5(_PLACE_ID_NAMESPACE, f"{provider.value}:{provider_place_id}")


class Place(BaseModel):
    """A normalized point of interest, ready for optimization to consume.

    Fields map directly to what a future scoring/scheduling engine needs
    (estimated_visit_duration_minutes, indoor_outdoor, opening_hours) without
    this model performing any of that reasoning itself.
    """

    id: uuid.UUID
    provider: ProviderName
    provider_place_id: str
    name: str
    latitude: float = Field(ge=-90, le=90)
    longitude: float = Field(ge=-180, le=180)
    address: str | None = None
    categories: list[str] = Field(default_factory=list)
    rating: float | None = Field(default=None, ge=0, le=5)
    popularity: float | None = Field(default=None, ge=0, le=1)
    price_level: int | None = Field(default=None, ge=0, le=4)
    estimated_visit_duration_minutes: int | None = Field(default=None, gt=0)
    indoor_outdoor: IndoorOutdoor = IndoorOutdoor.OUTDOOR
    accessibility: dict[str, bool | str] = Field(default_factory=dict)
    opening_hours: OpeningHours | None = None
    metadata: dict[str, str] = Field(default_factory=dict)

    # A place's *default* priority as suggested by whoever produced it --
    # provider-discovered places default to DISCOVERED. This is only a
    # suggestion; it is not authoritative until a user (or, later, the
    # optimizer) confirms it via `PlaceSelection`.
    default_priority: PlacePriority = PlacePriority.DISCOVERED

    model_config = {"frozen": True}


class PlaceCreate(BaseModel):
    """Fields a provider supplies before the deterministic id is computed."""

    provider: ProviderName
    provider_place_id: str
    name: str
    latitude: float = Field(ge=-90, le=90)
    longitude: float = Field(ge=-180, le=180)
    address: str | None = None
    categories: list[str] = Field(default_factory=list)
    rating: float | None = Field(default=None, ge=0, le=5)
    popularity: float | None = Field(default=None, ge=0, le=1)
    price_level: int | None = Field(default=None, ge=0, le=4)
    estimated_visit_duration_minutes: int | None = Field(default=None, gt=0)
    indoor_outdoor: IndoorOutdoor = IndoorOutdoor.OUTDOOR
    accessibility: dict[str, bool | str] = Field(default_factory=dict)
    opening_hours: OpeningHours | None = None
    metadata: dict[str, str] = Field(default_factory=dict)
    default_priority: PlacePriority = PlacePriority.DISCOVERED

    def to_place(self) -> Place:
        return Place(
            id=compute_place_id(self.provider, self.provider_place_id),
            provider=self.provider,
            provider_place_id=self.provider_place_id,
            name=self.name,
            latitude=self.latitude,
            longitude=self.longitude,
            address=self.address,
            categories=self.categories,
            rating=self.rating,
            popularity=self.popularity,
            price_level=self.price_level,
            estimated_visit_duration_minutes=self.estimated_visit_duration_minutes,
            indoor_outdoor=self.indoor_outdoor,
            accessibility=self.accessibility,
            opening_hours=self.opening_hours,
            metadata=self.metadata,
            default_priority=self.default_priority,
        )


class PlaceRecord(Place):
    """A `Place` as persisted, including storage metadata."""

    created_at: datetime
    updated_at: datetime


class PlaceSelection(BaseModel):
    """A user's explicit priority assignment for a place.

    This is the domain-level realization of MUST_VISIT / NICE_TO_HAVE /
    DISCOVERED classification requested by the product spec. Phase 2 only
    validates and echoes this; it is not yet attached to a `Trip` (that
    requires the `Trip`/`TripPlacePreference` schema introduced in a later
    phase) and it plays no role in optimization yet.
    """

    place: Place
    priority: PlacePriority
    notes: str | None = None
