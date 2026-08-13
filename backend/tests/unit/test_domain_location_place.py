from __future__ import annotations

from datetime import datetime, time

from app.domain.enums import IndoorOutdoor, LocationSource, ProviderName
from app.domain.geo import Coordinates, haversine_distance_km
from app.domain.location import LocationCreate, compute_location_id
from app.domain.opening_hours import DayOfWeek, OpeningHours, TimePeriod
from app.domain.place import PlaceCreate, compute_place_id


def test_location_id_is_deterministic() -> None:
    a = compute_location_id(ProviderName.DEMO, "demo:city:chennai")
    b = compute_location_id(ProviderName.DEMO, "demo:city:chennai")
    assert a == b


def test_location_create_to_location() -> None:
    location = LocationCreate(
        name="Chennai",
        latitude=13.0827,
        longitude=80.2707,
        address="Chennai, India",
        provider=ProviderName.DEMO,
        provider_place_id="demo:city:chennai",
        source=LocationSource.SEARCH,
    ).to_location()
    assert location.name == "Chennai"
    assert location.provider is ProviderName.DEMO


def test_place_id_is_deterministic() -> None:
    a = compute_place_id(ProviderName.DEMO, "demo:chennai:marina-beach")
    b = compute_place_id(ProviderName.DEMO, "demo:chennai:marina-beach")
    assert a == b


def test_place_create_to_place() -> None:
    place = PlaceCreate(
        provider=ProviderName.DEMO,
        provider_place_id="demo:test:place",
        name="Test Place",
        latitude=13.0,
        longitude=80.0,
        categories=["history"],
        rating=4.5,
        estimated_visit_duration_minutes=60,
        indoor_outdoor=IndoorOutdoor.INDOOR,
    ).to_place()
    assert place.id == compute_place_id(ProviderName.DEMO, "demo:test:place")
    assert place.indoor_outdoor is IndoorOutdoor.INDOOR


def test_opening_hours_is_open_at() -> None:
    hours = OpeningHours(
        periods_by_day={
            DayOfWeek.MONDAY: [TimePeriod(opens=time(9, 0), closes=time(17, 0))],
        }
    )
    assert hours.is_open_at(datetime(2026, 8, 10, 10, 0))  # Monday
    assert not hours.is_open_at(datetime(2026, 8, 10, 18, 0))
    assert not hours.is_open_at(datetime(2026, 8, 11, 10, 0))  # Tuesday


def test_haversine_distance_known_points() -> None:
    chennai = Coordinates(latitude=13.0827, longitude=80.2707)
    marina = Coordinates(latitude=13.0500, longitude=80.2824)
    distance = haversine_distance_km(chennai, marina)
    assert 3.0 < distance < 5.0
