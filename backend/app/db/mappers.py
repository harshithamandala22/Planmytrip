"""ORM ↔ domain conversion helpers.

Keeps SQLAlchemy entities out of the API/service response path. Services
persist via these mappers and always hand domain objects upward.
"""

from __future__ import annotations

from datetime import time

from app.db.models.location import LocationModel
from app.db.models.place import PlaceModel
from app.domain.enums import IndoorOutdoor, LocationSource, ProviderName
from app.domain.location import Location, LocationRecord
from app.domain.opening_hours import DayOfWeek, OpeningHours, TimePeriod
from app.domain.place import Place, PlaceRecord


def location_to_model(location: Location) -> LocationModel:
    return LocationModel(
        id=location.id,
        name=location.name,
        latitude=location.latitude,
        longitude=location.longitude,
        address=location.address,
        provider=location.provider.value,
        provider_place_id=location.provider_place_id,
        source=location.source,
    )


def location_from_model(model: LocationModel) -> LocationRecord:
    return LocationRecord(
        id=model.id,
        name=model.name,
        latitude=model.latitude,
        longitude=model.longitude,
        address=model.address,
        provider=ProviderName(model.provider),
        provider_place_id=model.provider_place_id,
        source=model.source if isinstance(model.source, LocationSource) else LocationSource(model.source),
        created_at=model.created_at,
        updated_at=model.updated_at,
    )


def place_to_model(place: Place) -> PlaceModel:
    return PlaceModel(
        id=place.id,
        provider=place.provider.value,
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
        opening_hours=_opening_hours_to_dict(place.opening_hours),
        extra_metadata=dict(place.metadata),
    )


def place_from_model(model: PlaceModel) -> PlaceRecord:
    indoor = (
        model.indoor_outdoor
        if isinstance(model.indoor_outdoor, IndoorOutdoor)
        else IndoorOutdoor(model.indoor_outdoor)
    )
    return PlaceRecord(
        id=model.id,
        provider=ProviderName(model.provider),
        provider_place_id=model.provider_place_id,
        name=model.name,
        latitude=model.latitude,
        longitude=model.longitude,
        address=model.address,
        categories=list(model.categories or []),
        rating=model.rating,
        popularity=model.popularity,
        price_level=model.price_level,
        estimated_visit_duration_minutes=model.estimated_visit_duration_minutes,
        indoor_outdoor=indoor,
        accessibility=dict(model.accessibility or {}),
        opening_hours=_opening_hours_from_dict(model.opening_hours),
        metadata=dict(model.extra_metadata or {}),
        created_at=model.created_at,
        updated_at=model.updated_at,
    )


def opening_hours_to_storage(hours: OpeningHours | None) -> dict | None:
    """Serialize OpeningHours for JSON/JSONB columns."""
    return _opening_hours_to_dict(hours)


def _opening_hours_to_dict(hours: OpeningHours | None) -> dict | None:
    if hours is None:
        return None
    periods: dict[str, list[dict[str, str]]] = {}
    for day, day_periods in hours.periods_by_day.items():
        periods[day.name] = [
            {"opens": p.opens.strftime("%H:%M"), "closes": p.closes.strftime("%H:%M")}
            for p in day_periods
        ]
    return {"is_24_hours": hours.is_24_hours, "periods_by_day": periods}


def _opening_hours_from_dict(payload: dict | None) -> OpeningHours | None:
    if not payload:
        return None
    raw_periods = payload.get("periods_by_day") or {}
    periods: dict[DayOfWeek, list[TimePeriod]] = {}
    for day_name, day_periods in raw_periods.items():
        day = DayOfWeek[day_name] if isinstance(day_name, str) else DayOfWeek(day_name)
        periods[day] = [
            TimePeriod(
                opens=time.fromisoformat(item["opens"]),
                closes=time.fromisoformat(item["closes"]),
            )
            for item in day_periods
        ]
    return OpeningHours(
        periods_by_day=periods,
        is_24_hours=bool(payload.get("is_24_hours", False)),
    )
