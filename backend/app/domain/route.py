"""Normalized route-matrix value objects.

Shared by RouteProvider adapters and the graph builder. Kept in the domain
layer so ``app.algorithms`` never needs to import ``app.providers``.
"""

from __future__ import annotations

from dataclasses import dataclass

from app.domain.enums import TravelMode


@dataclass(frozen=True, slots=True)
class RouteLeg:
    """Normalized travel data between two places (by domain place id string)."""

    origin_place_id: str
    destination_place_id: str
    distance_km: float
    travel_time_minutes: float
    cost: float = 0.0
    travel_mode: TravelMode = TravelMode.DRIVING
    # Phase 11: ordered (lat, lon) path. Empty when unavailable.
    geometry: tuple[tuple[float, float], ...] = ()
    geometry_source: str = "NONE"


@dataclass(frozen=True, slots=True)
class RouteMatrix:
    """Pairwise route legs for a set of places."""

    legs: tuple[RouteLeg, ...]
    place_ids: tuple[str, ...]

    def leg(self, origin_place_id: str, destination_place_id: str) -> RouteLeg | None:
        for item in self.legs:
            if (
                item.origin_place_id == origin_place_id
                and item.destination_place_id == destination_place_id
            ):
                return item
        return None
