"""Place API DTOs."""

from __future__ import annotations

import uuid

from pydantic import BaseModel, Field, model_validator

from app.domain.enums import IndoorOutdoor, PlacePriority, ProviderName
from app.domain.place import Place, PlaceSelection


class CoordinatesInput(BaseModel):
    latitude: float = Field(..., ge=-90, le=90)
    longitude: float = Field(..., ge=-180, le=180)


class PlaceSearchRequest(BaseModel):
    location: CoordinatesInput
    query: str | None = Field(default=None, max_length=200, examples=["historical places"])
    category: str | None = Field(default=None, max_length=100, examples=["history"])
    radius: int | None = Field(default=None, gt=0, examples=[10000])
    limit: int | None = Field(default=None, gt=0, examples=[20])


class PlaceResolveRequest(BaseModel):
    query: str | None = Field(default=None, max_length=1000, examples=["Marina Beach"])
    provider_place_id: str | None = Field(default=None, max_length=255)
    latitude: float | None = Field(default=None, ge=-90, le=90)
    longitude: float | None = Field(default=None, ge=-180, le=180)
    near: CoordinatesInput | None = None
    priority: PlacePriority | None = Field(
        default=None,
        description="Optional priority classification (MUST_VISIT / NICE_TO_HAVE / DISCOVERED).",
    )

    @model_validator(mode="after")
    def _require_identity(self) -> PlaceResolveRequest:
        has_coords = self.latitude is not None or self.longitude is not None
        if has_coords and (self.latitude is None or self.longitude is None):
            raise ValueError("Both latitude and longitude are required together.")
        if not self.query and not self.provider_place_id and not has_coords:
            raise ValueError("Provide query, provider_place_id, or coordinates.")
        return self


class OpeningHoursPeriodResponse(BaseModel):
    day: str
    opens: str
    closes: str


class OpeningHoursResponse(BaseModel):
    is_24_hours: bool = False
    periods: list[OpeningHoursPeriodResponse] = Field(default_factory=list)


class PlaceResponse(BaseModel):
    id: uuid.UUID
    provider: ProviderName
    provider_place_id: str
    name: str
    latitude: float
    longitude: float
    address: str | None
    categories: list[str]
    rating: float | None
    popularity: float | None
    price_level: int | None
    estimated_visit_duration_minutes: int | None
    indoor_outdoor: IndoorOutdoor
    accessibility: dict[str, bool | str]
    opening_hours: OpeningHoursResponse | None
    metadata: dict[str, str]
    default_priority: PlacePriority

    @classmethod
    def from_domain(cls, place: Place) -> PlaceResponse:
        hours = None
        if place.opening_hours is not None:
            hours = OpeningHoursResponse(
                is_24_hours=place.opening_hours.is_24_hours,
                periods=[
                    OpeningHoursPeriodResponse(**row)
                    for row in place.opening_hours.as_period_list()
                ],
            )
        return cls(
            id=place.id,
            provider=place.provider,
            provider_place_id=place.provider_place_id,
            name=place.name,
            latitude=place.latitude,
            longitude=place.longitude,
            address=place.address,
            categories=list(place.categories),
            rating=place.rating,
            popularity=place.popularity,
            price_level=place.price_level,
            estimated_visit_duration_minutes=place.estimated_visit_duration_minutes,
            indoor_outdoor=place.indoor_outdoor,
            accessibility=dict(place.accessibility),
            opening_hours=hours,
            metadata=dict(place.metadata),
            default_priority=place.default_priority,
        )


class PlaceSelectionResponse(BaseModel):
    place: PlaceResponse
    priority: PlacePriority
    notes: str | None = None

    @classmethod
    def from_domain(cls, selection: PlaceSelection) -> PlaceSelectionResponse:
        return cls(
            place=PlaceResponse.from_domain(selection.place),
            priority=selection.priority,
            notes=selection.notes,
        )


class PlaceSearchResponse(BaseModel):
    count: int
    places: list[PlaceResponse]


class PlaceResolveResponse(BaseModel):
    place: PlaceResponse
    priority: PlacePriority | None = None
