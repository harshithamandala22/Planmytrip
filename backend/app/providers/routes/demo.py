"""Deterministic demo route matrix for Chennai places.

These values are **synthetic demo data**, not live Google Maps measurements.
Distances are derived from the haversine great-circle formula between place
coordinates; travel times assume a constant urban driving speed; costs use
a fixed per-km rate. Same place set always yields the same matrix.
"""

from __future__ import annotations

from app.core.exceptions import ValidationAppError
from app.domain.enums import ProviderName, TravelMode
from app.domain.geo import Coordinates, haversine_distance_km
from app.domain.geo_path import GeometrySource, interpolate_path
from app.domain.place import Place
from app.domain.route import RouteLeg, RouteMatrix

# Synthetic urban driving model -- documented demo constants, not live data.
_AVG_SPEED_KMH = 22.0
_COST_PER_KM = 18.0  # INR-ish demo units
_MIN_TRAVEL_MINUTES = 3.0


class DemoRouteProvider:
    """In-memory RouteProvider backed by haversine-derived demo weights."""

    @property
    def name(self) -> str:
        return ProviderName.DEMO.value

    async def compute_route_matrix(
        self,
        origins: list[Place],
        destinations: list[Place],
        *,
        travel_mode: TravelMode = TravelMode.DRIVING,
    ) -> RouteMatrix:
        if not origins or not destinations:
            raise ValidationAppError(
                "Origins and destinations are required to compute a route matrix.",
                details={
                    "origin_count": len(origins),
                    "destination_count": len(destinations),
                },
            )

        seen: dict[str, Place] = {}
        for place in [*origins, *destinations]:
            seen[str(place.id)] = place
        place_ids = tuple(seen.keys())

        legs: list[RouteLeg] = []
        for origin in origins:
            for destination in destinations:
                if str(origin.id) == str(destination.id):
                    continue
                distance = haversine_distance_km(
                    Coordinates(latitude=origin.latitude, longitude=origin.longitude),
                    Coordinates(
                        latitude=destination.latitude,
                        longitude=destination.longitude,
                    ),
                )
                distance = round(distance, 4)
                travel_time = max(
                    _MIN_TRAVEL_MINUTES,
                    round((distance / _AVG_SPEED_KMH) * 60.0, 2),
                )
                cost = round(distance * _COST_PER_KM, 2)
                geometry = interpolate_path(
                    Coordinates(latitude=origin.latitude, longitude=origin.longitude),
                    Coordinates(
                        latitude=destination.latitude,
                        longitude=destination.longitude,
                    ),
                )
                legs.append(
                    RouteLeg(
                        origin_place_id=str(origin.id),
                        destination_place_id=str(destination.id),
                        distance_km=distance,
                        travel_time_minutes=travel_time,
                        cost=cost,
                        travel_mode=travel_mode,
                        geometry=geometry,
                        geometry_source=GeometrySource.DEMO_SYNTHETIC.value,
                    )
                )

        return RouteMatrix(legs=tuple(legs), place_ids=place_ids)

    async def build_matrix(
        self,
        places: list[Place],
        *,
        travel_mode: TravelMode = TravelMode.DRIVING,
    ) -> RouteMatrix:
        if len(places) < 2:
            raise ValidationAppError(
                "At least two places are required to build a route matrix.",
                details={"place_count": len(places)},
            )

        unique: dict[str, Place] = {}
        for place in places:
            unique[str(place.id)] = place
        ordered = list(unique.values())
        return await self.compute_route_matrix(
            ordered, ordered, travel_mode=travel_mode
        )
