"""Presentation DTOs for map rendering (Phase 11) — not planning domain."""

from __future__ import annotations

from dataclasses import dataclass


@dataclass(frozen=True, slots=True)
class MapMarker:
    place_id: str
    place_name: str
    latitude: float
    longitude: float
    day: int
    sequence: int
    priority: str
    scheduled_start: str | None
    scheduled_end: str | None
    visit_duration_minutes: int | None
    weather_suitability: float | None = None
    outdoor_suitability_label: str | None = None


@dataclass(frozen=True, slots=True)
class MapRouteSegment:
    day: int
    sequence: int
    from_place_id: str
    to_place_id: str
    from_name: str
    to_name: str
    distance_km: float
    duration_minutes: float
    travel_mode: str
    geometry: tuple[tuple[float, float], ...]
    geometry_source: str


@dataclass(frozen=True, slots=True)
class MapItinerary:
    markers: tuple[MapMarker, ...]
    segments: tuple[MapRouteSegment, ...]
    days: tuple[int, ...]
    bounds: tuple[float, float, float, float] | None  # south, west, north, east
    geometry_available: bool
    is_demo_geometry: bool
