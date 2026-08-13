from __future__ import annotations

from datetime import date, datetime, time

import pytest

from app.algorithms.scheduling.opening_fit import find_feasible_visit_slot, place_open_on
from app.algorithms.scheduling.scheduler import SchedulablePlace, schedule_itinerary
from app.domain.enums import PlacePriority
from app.domain.itinerary import TimeWindow
from app.domain.opening_hours import DayOfWeek, OpeningHours, TimePeriod
from app.domain.place import Place
from app.domain.planning import TripObjective
from app.domain.route import RouteLeg, RouteMatrix
from app.domain.scheduling import ScheduleRequestConfig
from app.providers.places.demo_data import DEMO_PLACES


def _place_by_key(key: str) -> Place:
    for place in DEMO_PLACES:
        if place.provider_place_id == key or place.name == key:
            return place
    raise AssertionError(key)


def test_place_open_all_day() -> None:
    marina = _place_by_key("demo:chennai:marina-beach")
    assert place_open_on(marina, date(2026, 8, 15))


def test_place_closed_friday() -> None:
    fort = _place_by_key("demo:chennai:fort-st-george")
    # 2026-08-14 is Friday
    assert not place_open_on(fort, date(2026, 8, 14))
    assert place_open_on(fort, date(2026, 8, 15))


def test_multiple_opening_windows() -> None:
    hours = OpeningHours(
        periods_by_day={
            DayOfWeek.SATURDAY: [
                TimePeriod(opens=time(9, 0), closes=time(13, 0)),
                TimePeriod(opens=time(16, 0), closes=time(20, 0)),
            ]
        }
    )
    place = _place_by_key("demo:chennai:marina-beach").model_copy(
        update={"opening_hours": hours}
    )
    # Arrive 14:00 → wait until 16:00 afternoon window
    slot = find_feasible_visit_slot(
        place=place,
        earliest_arrival=datetime(2026, 8, 15, 14, 0),
        visit_minutes=60,
        day_end=time(20, 0),
        allow_wait=True,
        max_wait_minutes=180,
    )
    assert slot is not None
    assert slot.arrival.time() == time(16, 0)
    assert slot.departure.time() == time(17, 0)
    assert slot.wait_minutes == 120


def test_visit_exactly_at_opening() -> None:
    fort = _place_by_key("demo:chennai:fort-st-george")
    slot = find_feasible_visit_slot(
        place=fort,
        earliest_arrival=datetime(2026, 8, 15, 9, 0),
        visit_minutes=90,
        day_end=time(20, 0),
        allow_wait=True,
        max_wait_minutes=60,
    )
    assert slot is not None
    assert slot.arrival.time() == time(9, 0)
    assert slot.departure.time() == time(10, 30)


def test_visit_extending_past_closing_invalid() -> None:
    fort = _place_by_key("demo:chennai:fort-st-george")
    slot = find_feasible_visit_slot(
        place=fort,
        earliest_arrival=datetime(2026, 8, 15, 16, 0),
        visit_minutes=90,
        day_end=time(20, 0),
        allow_wait=True,
        max_wait_minutes=60,
    )
    assert slot is None


def test_waiting_for_opening() -> None:
    museum = _place_by_key("demo:chennai:government-museum")
    slot = find_feasible_visit_slot(
        place=museum,
        earliest_arrival=datetime(2026, 8, 15, 8, 30),
        visit_minutes=90,
        day_end=time(20, 0),
        allow_wait=True,
        max_wait_minutes=90,
    )
    assert slot is not None
    assert slot.wait_minutes == 60
    assert slot.arrival.time() == time(9, 30)


def test_avoided_window_shifts_visit() -> None:
    marina = _place_by_key("demo:chennai:marina-beach")
    slot = find_feasible_visit_slot(
        place=marina,
        earliest_arrival=datetime(2026, 8, 15, 12, 0),
        visit_minutes=60,
        day_end=time(20, 0),
        allow_wait=True,
        max_wait_minutes=180,
        avoided_windows=(TimeWindow(start=time(12, 0), end=time(16, 0)),),
        avoided_hard=True,
    )
    assert slot is not None
    assert slot.arrival.time() == time(16, 0)


def _matrix_for(places: list[Place]) -> RouteMatrix:
    legs: list[RouteLeg] = []
    ids = [str(p.id) for p in places]
    for a in places:
        for b in places:
            if a.id == b.id:
                continue
            # Rough deterministic distance from lat/lon delta
            dist = abs(a.latitude - b.latitude) * 111 + abs(a.longitude - b.longitude) * 100
            dist = max(1.0, dist)
            legs.append(
                RouteLeg(
                    origin_place_id=str(a.id),
                    destination_place_id=str(b.id),
                    distance_km=dist,
                    travel_time_minutes=dist * 3,
                    cost=dist * 10,
                )
            )
    return RouteMatrix(legs=tuple(legs), place_ids=tuple(ids))


def test_scheduler_one_day_must_visit() -> None:
    origin = _place_by_key("demo:chennai:kapaleeshwarar-temple")
    marina = _place_by_key("demo:chennai:marina-beach")
    basilica = _place_by_key("demo:chennai:san-thome-basilica")
    ordered = [
        SchedulablePlace(marina, PlacePriority.MUST_VISIT),
        SchedulablePlace(basilica, PlacePriority.NICE_TO_HAVE),
    ]
    places = [origin, marina, basilica]
    result = schedule_itinerary(
        ordered=ordered,
        origin=origin,
        destination=None,
        accommodation=None,
        matrix=_matrix_for(places),
        config=ScheduleRequestConfig(
            start_date=date(2026, 8, 15),
            end_date=date(2026, 8, 15),
            day_start=time(9, 0),
            day_end=time(20, 0),
            objective=TripObjective.BALANCED,
        ),
        price_level_cost_unit=250,
        default_visit_duration_minutes=60,
    )
    assert result.feasible
    assert len(result.days) == 1
    names = [s.place_name for s in result.days[0].stops]
    assert "Marina Beach" in names
    for stop in result.days[0].stops:
        assert stop.arrival < stop.departure
        delta = (stop.departure - stop.arrival).total_seconds() / 60
        assert abs(delta - stop.visit_duration_minutes) < 1e-6


def test_scheduler_multi_day_distribution() -> None:
    origin = _place_by_key("demo:chennai:kapaleeshwarar-temple")
    picks = [
        "demo:chennai:marina-beach",
        "demo:chennai:fort-st-george",
        "demo:chennai:san-thome-basilica",
        "demo:chennai:government-museum",
        "demo:chennai:guindy-national-park",
        "demo:chennai:valluvar-kottam",
    ]
    ordered = [
        SchedulablePlace(_place_by_key(k), PlacePriority.MUST_VISIT) for k in picks[:3]
    ] + [
        SchedulablePlace(_place_by_key(k), PlacePriority.NICE_TO_HAVE) for k in picks[3:]
    ]
    places = [origin, *[o.place for o in ordered]]
    result = schedule_itinerary(
        ordered=ordered,
        origin=origin,
        destination=None,
        accommodation=None,
        matrix=_matrix_for(places),
        config=ScheduleRequestConfig(
            start_date=date(2026, 8, 15),
            end_date=date(2026, 8, 17),
            day_start=time(9, 0),
            day_end=time(18, 0),
            max_attractions_per_day=3,
            objective=TripObjective.BALANCED,
        ),
        price_level_cost_unit=250,
        default_visit_duration_minutes=60,
    )
    assert result.feasible
    assert result.summary.number_of_days == 3
    counts = [len(d.stops) for d in result.days]
    assert sum(counts) >= 3  # all MUST
    # Not forced equal split of 2/2/2 only — packing may be uneven.
    assert max(counts) <= 3


def test_must_closed_all_days_infeasible() -> None:
    origin = _place_by_key("demo:chennai:marina-beach")
    # Rippon Building is weekday-only in demo data.
    rippon = _place_by_key("demo:chennai:rippon-building")
    ordered = [SchedulablePlace(rippon, PlacePriority.MUST_VISIT)]
    # Saturday-Sunday only trip
    result = schedule_itinerary(
        ordered=ordered,
        origin=origin,
        destination=None,
        accommodation=None,
        matrix=_matrix_for([origin, rippon]),
        config=ScheduleRequestConfig(
            start_date=date(2026, 8, 15),  # Saturday
            end_date=date(2026, 8, 16),  # Sunday
            day_start=time(9, 0),
            day_end=time(20, 0),
        ),
        price_level_cost_unit=250,
        default_visit_duration_minutes=60,
    )
    assert not result.feasible
    assert any(v.constraint.value == "OPENING_HOURS" for v in result.feasibility.violations)
    assert result.relaxation_suggestions


def test_lunch_insertion() -> None:
    origin = _place_by_key("demo:chennai:kapaleeshwarar-temple")
    marina = _place_by_key("demo:chennai:marina-beach")
    museum = _place_by_key("demo:chennai:government-museum")
    ordered = [
        SchedulablePlace(marina, PlacePriority.MUST_VISIT),
        SchedulablePlace(museum, PlacePriority.MUST_VISIT),
    ]
    result = schedule_itinerary(
        ordered=ordered,
        origin=origin,
        destination=None,
        accommodation=None,
        matrix=_matrix_for([origin, marina, museum]),
        config=ScheduleRequestConfig(
            start_date=date(2026, 8, 15),
            end_date=date(2026, 8, 15),
            day_start=time(9, 0),
            day_end=time(20, 0),
        ),
        price_level_cost_unit=250,
        default_visit_duration_minutes=90,
    )
    assert result.feasible
    meals = result.days[0].meals
    assert any(m.meal_type.value == "LUNCH" for m in meals)


def test_no_overlapping_timeline_items() -> None:
    origin = _place_by_key("demo:chennai:kapaleeshwarar-temple")
    ordered = [
        SchedulablePlace(_place_by_key("demo:chennai:marina-beach"), PlacePriority.MUST_VISIT),
        SchedulablePlace(
            _place_by_key("demo:chennai:san-thome-basilica"), PlacePriority.MUST_VISIT
        ),
        SchedulablePlace(
            _place_by_key("demo:chennai:elliot-beach"), PlacePriority.NICE_TO_HAVE
        ),
    ]
    places = [origin, *[o.place for o in ordered]]
    result = schedule_itinerary(
        ordered=ordered,
        origin=origin,
        destination=None,
        accommodation=None,
        matrix=_matrix_for(places),
        config=ScheduleRequestConfig(
            start_date=date(2026, 8, 15),
            end_date=date(2026, 8, 15),
        ),
        price_level_cost_unit=250,
        default_visit_duration_minutes=60,
    )
    assert result.feasible
    timeline = list(result.days[0].timeline)
    for a, b in zip(timeline, timeline[1:], strict=False):
        assert a.end <= b.start + __import__("datetime").timedelta(seconds=1)


@pytest.mark.benchmark
def test_scheduler_benchmark_sizes() -> None:
    """Optional benchmark — excluded from default CI via marker if configured."""
    origin = _place_by_key("demo:chennai:kapaleeshwarar-temple")
    catalog = [p for p in DEMO_PLACES if p.provider_place_id != origin.provider_place_id]
    for n in (5, 10, 15):
        ordered = [
            SchedulablePlace(p, PlacePriority.NICE_TO_HAVE if i % 3 else PlacePriority.MUST_VISIT)
            for i, p in enumerate(catalog[:n])
        ]
        places = [origin, *[o.place for o in ordered]]
        result = schedule_itinerary(
            ordered=ordered,
            origin=origin,
            destination=None,
            accommodation=None,
            matrix=_matrix_for(places),
            config=ScheduleRequestConfig(
                start_date=date(2026, 8, 15),
                end_date=date(2026, 8, 17),
                day_start=time(9, 0),
                day_end=time(20, 0),
                max_attractions_per_day=6,
            ),
            price_level_cost_unit=250,
            default_visit_duration_minutes=45,
        )
        assert result.metadata["execution_time_ms"] < 2000
