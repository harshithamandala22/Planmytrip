"""Map presentation DTOs (Phase 11)."""

from __future__ import annotations

from pydantic import BaseModel, Field

from app.domain.map_itinerary import MapItinerary


class MapMarkerResponse(BaseModel):
    place_id: str
    place_name: str
    latitude: float
    longitude: float
    day: int
    sequence: int
    priority: str
    scheduled_start: str | None = None
    scheduled_end: str | None = None
    visit_duration_minutes: int | None = None
    weather_suitability: float | None = None
    outdoor_suitability_label: str | None = None


class MapRouteSegmentResponse(BaseModel):
    day: int
    sequence: int
    from_place_id: str
    to_place_id: str
    from_name: str
    to_name: str
    distance_km: float
    duration_minutes: float
    travel_mode: str
    geometry: list[list[float]] = Field(default_factory=list)
    geometry_source: str = "NONE"


class MapItineraryResponse(BaseModel):
    markers: list[MapMarkerResponse]
    segments: list[MapRouteSegmentResponse]
    days: list[int]
    bounds: list[float] | None = None  # south, west, north, east
    geometry_available: bool = False
    is_demo_geometry: bool = False

    @classmethod
    def from_domain(cls, model: MapItinerary) -> MapItineraryResponse:
        return cls(
            markers=[
                MapMarkerResponse(
                    place_id=m.place_id,
                    place_name=m.place_name,
                    latitude=m.latitude,
                    longitude=m.longitude,
                    day=m.day,
                    sequence=m.sequence,
                    priority=m.priority,
                    scheduled_start=m.scheduled_start,
                    scheduled_end=m.scheduled_end,
                    visit_duration_minutes=m.visit_duration_minutes,
                    weather_suitability=m.weather_suitability,
                    outdoor_suitability_label=m.outdoor_suitability_label,
                )
                for m in model.markers
            ],
            segments=[
                MapRouteSegmentResponse(
                    day=s.day,
                    sequence=s.sequence,
                    from_place_id=s.from_place_id,
                    to_place_id=s.to_place_id,
                    from_name=s.from_name,
                    to_name=s.to_name,
                    distance_km=s.distance_km,
                    duration_minutes=s.duration_minutes,
                    travel_mode=s.travel_mode,
                    geometry=[[lat, lon] for lat, lon in s.geometry],
                    geometry_source=s.geometry_source,
                )
                for s in model.segments
            ],
            days=list(model.days),
            bounds=list(model.bounds) if model.bounds else None,
            geometry_available=model.geometry_available,
            is_demo_geometry=model.is_demo_geometry,
        )
