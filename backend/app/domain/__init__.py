"""Domain layer: pure models and business rules.

Contains the core concepts of the product -- Location, Place,
PlacePriority (MUST_VISIT / NICE_TO_HAVE / DISCOVERED), OpeningHours, and
geographic value objects. This package must not import from `providers/`
or any HTTP/LLM client; it is pure Python plus Pydantic models.
"""

from app.domain.enums import (
    IndoorOutdoor,
    LocationSource,
    PlacePriority,
    ProviderName,
    TravelMode,
)
from app.domain.geo import Coordinates, haversine_distance_km
from app.domain.location import Location, LocationCreate, LocationRecord
from app.domain.opening_hours import DayOfWeek, OpeningHours, TimePeriod
from app.domain.place import Place, PlaceCreate, PlaceRecord, PlaceSelection
from app.domain.route import RouteLeg, RouteMatrix

__all__ = [
    "Coordinates",
    "DayOfWeek",
    "IndoorOutdoor",
    "Location",
    "LocationCreate",
    "LocationRecord",
    "LocationSource",
    "OpeningHours",
    "Place",
    "PlaceCreate",
    "PlacePriority",
    "PlaceRecord",
    "PlaceSelection",
    "ProviderName",
    "RouteLeg",
    "RouteMatrix",
    "TimePeriod",
    "TravelMode",
    "haversine_distance_km",
]
