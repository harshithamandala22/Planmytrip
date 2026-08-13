"""Geographic value objects and basic geometry utilities.

`haversine_distance_km` is plain coordinate geometry, not a DSA/optimization
algorithm -- it is a building block that the (future) graph engine will use
to weight edges, but it makes no routing or scheduling decisions itself.
"""

from __future__ import annotations

import math

from pydantic import BaseModel, Field

EARTH_RADIUS_KM = 6371.0088


class Coordinates(BaseModel):
    """A validated latitude/longitude pair."""

    latitude: float = Field(ge=-90, le=90)
    longitude: float = Field(ge=-180, le=180)

    model_config = {"frozen": True}


def haversine_distance_km(origin: Coordinates, destination: Coordinates) -> float:
    """Great-circle distance between two coordinates, in kilometers.

    Standard haversine formula. Used for search-radius filtering and as the
    admissible heuristic input for A* in a later phase -- not itself a
    shortest-path or optimization algorithm.
    """
    lat1, lon1 = math.radians(origin.latitude), math.radians(origin.longitude)
    lat2, lon2 = math.radians(destination.latitude), math.radians(destination.longitude)

    dlat = lat2 - lat1
    dlon = lon2 - lon1

    a = math.sin(dlat / 2) ** 2 + math.cos(lat1) * math.cos(lat2) * math.sin(dlon / 2) ** 2
    c = 2 * math.asin(math.sqrt(a))

    return EARTH_RADIUS_KM * c
