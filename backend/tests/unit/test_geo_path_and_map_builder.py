"""Phase 11: geometry helpers + map itinerary builder."""

from __future__ import annotations

from datetime import date, datetime, time

from app.domain.enums import PlacePriority, ProviderName, TravelMode
from app.domain.geo import Coordinates
from app.domain.geo_path import GeometrySource, decode_google_polyline, interpolate_path
from app.domain.itinerary import (
    ItineraryDay,
    ItineraryStop,
    ItinerarySummary,
    ScheduledItinerary,
)
from app.domain.place import PlaceCreate
from app.domain.planning import FeasibilityResult
from app.domain.route import RouteLeg, RouteMatrix
from app.services.map_itinerary_builder import build_map_itinerary


def _place(key: str, name: str, lat: float, lon: float):
    return PlaceCreate(
        provider=ProviderName.DEMO,
        provider_place_id=key,
        name=name,
        latitude=lat,
        longitude=lon,
    ).to_place()


def _two_stop_day(p1_id: str, p1_name: str, p2_id: str, p2_name: str, *, p2_priority):
    return ItineraryDay(
        day_number=1,
        date=date(2026, 8, 15),
        start_time=time(9, 0),
        end_time=time(18, 0),
        start_location_id=p1_id,
        start_location_name=p1_name,
        end_location_id=p2_id,
        end_location_name=p2_name,
        stops=(
            ItineraryStop(
                place_id=p1_id,
                place_name=p1_name,
                priority=PlacePriority.MUST_VISIT,
                arrival=datetime(2026, 8, 15, 9, 0),
                departure=datetime(2026, 8, 15, 10, 0),
                visit_duration_minutes=60,
                travel_from_previous_minutes=0.0,
                distance_from_previous_km=0.0,
                estimated_cost=0.0,
                opening_hours_status="OPEN",
                scheduling_reason="ok",
            ),
            ItineraryStop(
                place_id=p2_id,
                place_name=p2_name,
                priority=p2_priority,
                arrival=datetime(2026, 8, 15, 10, 18),
                departure=datetime(2026, 8, 15, 11, 18),
                visit_duration_minutes=60,
                travel_from_previous_minutes=18.0,
                distance_from_previous_km=4.2,
                estimated_cost=100.0,
                opening_hours_status="OPEN",
                scheduling_reason="ok",
            ),
        ),
        travel_segments=(),
        waits=(),
        meals=(),
        breaks=(),
        timeline=(),
        total_visit_duration_minutes=120,
        total_travel_duration_minutes=18.0,
        total_distance_km=4.2,
        total_cost=100.0,
        utilization=0.5,
        feasible=True,
    )


def _itinerary(day: ItineraryDay) -> ScheduledItinerary:
    return ScheduledItinerary(
        feasible=True,
        days=(day,),
        summary=ItinerarySummary(
            start_date=date(2026, 8, 15),
            end_date=date(2026, 8, 15),
            number_of_days=1,
            total_travel_time_minutes=18.0,
            total_distance_km=4.2,
            total_visit_time_minutes=120,
            total_cost=100.0,
            scheduled_attractions=2,
            unscheduled_attractions=0,
        ),
        unscheduled=(),
        feasibility=FeasibilityResult(feasible=True),
        score=None,
        relaxation_suggestions=(),
        metadata={},
        message=None,
    )


def test_interpolate_path_deterministic() -> None:
    a = Coordinates(latitude=13.05, longitude=80.25)
    b = Coordinates(latitude=13.08, longitude=80.28)
    p1 = interpolate_path(a, b, points=8)
    p2 = interpolate_path(a, b, points=8)
    assert p1 == p2
    assert len(p1) == 8
    assert p1[0] == (13.05, 80.25)
    assert p1[-1] == (13.08, 80.28)


def test_decode_google_polyline_roundtrip_simple() -> None:
    encoded = "_p~iF~ps|U_ulLnnqC_mqNvxq`@"
    points = decode_google_polyline(encoded)
    assert len(points) == 3
    assert abs(points[0][0] - 38.5) < 0.01
    assert abs(points[0][1] - (-120.2)) < 0.01


def test_decode_empty_polyline() -> None:
    assert decode_google_polyline("") == ()


def test_decode_invalid_polyline_returns_empty() -> None:
    assert decode_google_polyline("abcd") == ()


def test_map_builder_uses_provider_geometry_when_present() -> None:
    p1 = _place("demo:map:a", "A", 13.05, 80.25)
    p2 = _place("demo:map:b", "B", 13.08, 80.28)
    id1, id2 = str(p1.id), str(p2.id)
    geom = ((13.05, 80.25), (13.06, 80.26), (13.08, 80.28))
    matrix = RouteMatrix(
        legs=(
            RouteLeg(
                origin_place_id=id1,
                destination_place_id=id2,
                distance_km=4.2,
                travel_time_minutes=18.0,
                travel_mode=TravelMode.DRIVING,
                geometry=geom,
                geometry_source=GeometrySource.PROVIDER.value,
            ),
        ),
        place_ids=(id1, id2),
    )
    built = build_map_itinerary(
        _itinerary(_two_stop_day(id1, "A", id2, "B", p2_priority=PlacePriority.NICE_TO_HAVE)),
        {id1: p1, id2: p2},
        route_matrix=matrix,
    )
    assert len(built.markers) == 2
    assert built.markers[0].sequence == 1
    assert built.markers[0].priority == "MUST_VISIT"
    assert len(built.segments) == 1
    assert built.segments[0].geometry == geom
    assert built.segments[0].geometry_source == GeometrySource.PROVIDER.value
    assert built.geometry_available is True
    assert built.is_demo_geometry is False


def test_map_builder_synthesizes_demo_geometry_when_missing() -> None:
    p1 = _place("demo:map:c", "A", 13.05, 80.25)
    p2 = _place("demo:map:d", "B", 13.08, 80.28)
    id1, id2 = str(p1.id), str(p2.id)
    built = build_map_itinerary(
        _itinerary(_two_stop_day(id1, "A", id2, "B", p2_priority=PlacePriority.DISCOVERED)),
        {id1: p1, id2: p2},
    )
    assert built.segments[0].geometry_source == GeometrySource.DEMO_SYNTHETIC.value
    assert len(built.segments[0].geometry) >= 2
    assert built.is_demo_geometry is True
