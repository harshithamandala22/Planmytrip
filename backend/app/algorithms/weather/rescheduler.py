"""Minimal weather-aware rescheduling on top of a Phase 7 itinerary.

Preserves relative stop order within a day. Only moves a stop's clock time
when VisitScore improvement ≥ threshold and the new slot remains feasible
(opening hours, day bounds, avoided hours, no overlap with neighbors).
"""

from __future__ import annotations

from collections.abc import Mapping
from dataclasses import dataclass
from datetime import datetime, timedelta

from app.algorithms.scheduling.opening_fit import find_feasible_visit_slot
from app.algorithms.weather.best_time import BestTimeEngine
from app.algorithms.weather.visit_score import VisitScoreContext, VisitScoreEngine
from app.domain.enums import PlacePriority
from app.domain.itinerary import ItineraryDay, ItineraryStop, ScheduledItinerary
from app.domain.place import Place
from app.domain.scheduling import ScheduleRequestConfig
from app.domain.weather import (
    BestVisitTime,
    OutdoorSuitabilityLabel,
    WeatherAwareScheduleResult,
    WeatherAwareStopInfo,
    WeatherDayInfo,
    WeatherForecast,
    WeatherStatus,
)


@dataclass(frozen=True, slots=True)
class RescheduleDecision:
    place_id: str
    moved: bool
    old_arrival: datetime
    new_arrival: datetime
    old_score: float
    new_score: float
    reasons: tuple[str, ...]


def apply_weather_intelligence(
    *,
    plan: object,
    itinerary: ScheduledItinerary,
    places_by_id: Mapping[str, Place],
    priorities: Mapping[str, PlacePriority],
    forecast: WeatherForecast | None,
    weather_status: WeatherStatus,
    config: ScheduleRequestConfig,
    visit_score: VisitScoreEngine,
    best_time: BestTimeEngine,
    min_improvement: float,
    preference_scores: Mapping[str, float] | None = None,
) -> WeatherAwareScheduleResult:
    prefs = preference_scores or {}
    days_out: list[WeatherDayInfo] = []
    best_times: list[BestVisitTime] = []
    reschedule_count = 0
    trip_dates = [d.date for d in itinerary.days]

    for day in itinerary.days:
        stop_infos: list[WeatherAwareStopInfo] = []
        # Evaluate each stop; optionally shift within day gaps.
        adjusted_stops = list(day.stops)
        for index, stop in enumerate(day.stops):
            place = places_by_id.get(stop.place_id)
            if place is None:
                continue
            priority = priorities.get(stop.place_id, stop.priority)
            ctx = VisitScoreContext(
                priority=priority,
                visit_minutes=stop.visit_duration_minutes,
                day_end=config.day_end,
                preferred_windows=config.preferred_windows,
                avoided_windows=config.avoided_windows,
                avoided_hard=config.avoided_windows_hard,
                preference_score=prefs.get(stop.place_id, _priority_pref(priority)),
                rain_sensitivity_multiplier=config.rain_sensitivity_multiplier,
                heat_sensitivity_multiplier=config.heat_sensitivity_multiplier,
            )
            current_breakdown, current_weather = visit_score.score(
                place,
                stop.arrival,
                forecast=forecast,
                context=ctx,
            )
            recommendation = best_time.recommend(
                place,
                days=[day.date],
                day_start=config.day_start,
                day_end=config.day_end,
                forecast=forecast,
                context=ctx,
            )
            best_times.append(
                best_time.recommend(
                    place,
                    days=trip_dates,
                    day_start=config.day_start,
                    day_end=config.day_end,
                    forecast=forecast,
                    context=ctx,
                )
            )

            new_arrival = stop.arrival
            new_departure = stop.departure
            moved = False
            reasons = list(current_breakdown.reasons)

            improvement = (
                (recommendation.score - current_breakdown.total)
                if recommendation.score is not None
                else 0.0
            )
            candidate_end = (
                recommendation.recommended_end
                if recommendation.recommended_end is not None
                else (
                    recommendation.recommended_start
                    + timedelta(minutes=stop.visit_duration_minutes)
                    if recommendation.recommended_start is not None
                    else None
                )
            )
            if (
                weather_status.available
                and recommendation.recommended_start is not None
                and candidate_end is not None
                and recommendation.recommended_start.date() == day.date
                and improvement >= min_improvement
                and _slot_fits_day(
                    day=day,
                    index=index,
                    candidate_start=recommendation.recommended_start,
                    candidate_end=candidate_end,
                    place=place,
                    config=config,
                )
            ):
                new_arrival = recommendation.recommended_start
                new_departure = candidate_end
                moved = True
                reschedule_count += 1
                reasons = [
                    f"Rescheduled for VisitScore improvement "
                    f"+{improvement:.2f} (threshold {min_improvement:.2f}).",
                    *recommendation.reasons,
                ]
                adjusted_stops[index] = ItineraryStop(
                    place_id=stop.place_id,
                    place_name=stop.place_name,
                    priority=stop.priority,
                    arrival=new_arrival,
                    departure=new_departure,
                    visit_duration_minutes=stop.visit_duration_minutes,
                    travel_from_previous_minutes=stop.travel_from_previous_minutes,
                    distance_from_previous_km=stop.distance_from_previous_km,
                    estimated_cost=stop.estimated_cost,
                    opening_hours_status=stop.opening_hours_status,
                    scheduling_reason="; ".join(reasons[:3]),
                    waited_minutes=stop.waited_minutes,
                )

            stop_infos.append(
                WeatherAwareStopInfo(
                    place_id=stop.place_id,
                    place_name=stop.place_name,
                    arrival=new_arrival,
                    departure=new_departure,
                    visit_score=current_breakdown.total if not moved else recommendation.score,
                    weather_suitability=current_breakdown.weather,
                    weather=current_weather
                    if not moved
                    else (recommendation.weather or current_weather),
                    reasons=tuple(reasons[:6]),
                    rescheduled=moved,
                    previous_arrival=stop.arrival if moved else None,
                    previous_departure=stop.departure if moved else None,
                    best_time=recommendation,
                )
            )

        daily = forecast.daily_for(day.date) if forecast and forecast.available else None
        day_score = None
        if stop_infos:
            scores = [s.visit_score for s in stop_infos if s.visit_score is not None]
            if scores:
                day_score = round(sum(scores) / len(scores) * 100, 1)
        days_out.append(
            WeatherDayInfo(
                date=day.date,
                summary=daily,
                outdoor_suitability=(
                    daily.outdoor_suitability
                    if daily
                    else OutdoorSuitabilityLabel.UNKNOWN
                ),
                day_score=day_score,
                stops=tuple(stop_infos),
            )
        )

    # Rebuild itinerary with adjusted stop times (timeline left as Phase 7 baseline
    # plus stop-level weather annotations — full timeline rebuild kept minimal).
    new_days = []
    for day, weather_day in zip(itinerary.days, days_out, strict=True):
        stop_map = {s.place_id: s for s in weather_day.stops}
        new_stops = []
        for stop in day.stops:
            info = stop_map.get(stop.place_id)
            if info is None or not info.rescheduled:
                new_stops.append(stop)
            else:
                new_stops.append(
                    ItineraryStop(
                        place_id=stop.place_id,
                        place_name=stop.place_name,
                        priority=stop.priority,
                        arrival=info.arrival,
                        departure=info.departure,
                        visit_duration_minutes=stop.visit_duration_minutes,
                        travel_from_previous_minutes=stop.travel_from_previous_minutes,
                        distance_from_previous_km=stop.distance_from_previous_km,
                        estimated_cost=stop.estimated_cost,
                        opening_hours_status=stop.opening_hours_status,
                        scheduling_reason=stop.scheduling_reason
                        + " | weather-adjusted",
                        waited_minutes=stop.waited_minutes,
                    )
                )
        new_days.append(
            ItineraryDay(
                day_number=day.day_number,
                date=day.date,
                start_time=day.start_time,
                end_time=day.end_time,
                start_location_id=day.start_location_id,
                start_location_name=day.start_location_name,
                end_location_id=day.end_location_id,
                end_location_name=day.end_location_name,
                stops=tuple(new_stops),
                travel_segments=day.travel_segments,
                waits=day.waits,
                meals=day.meals,
                breaks=day.breaks,
                timeline=day.timeline,
                total_visit_duration_minutes=day.total_visit_duration_minutes,
                total_travel_duration_minutes=day.total_travel_duration_minutes,
                total_distance_km=day.total_distance_km,
                total_cost=day.total_cost,
                utilization=day.utilization,
                feasible=day.feasible,
                violations=day.violations,
            )
        )

    updated = ScheduledItinerary(
        feasible=itinerary.feasible,
        days=tuple(new_days),
        summary=itinerary.summary,
        unscheduled=itinerary.unscheduled,
        feasibility=itinerary.feasibility,
        score=itinerary.score,
        relaxation_suggestions=itinerary.relaxation_suggestions,
        metadata={
            **itinerary.metadata,
            "weather_available": weather_status.available,
            "weather_reschedule_count": reschedule_count,
        },
        message=itinerary.message,
    )

    return WeatherAwareScheduleResult(
        plan=plan,
        itinerary=updated,
        weather=weather_status,
        days=tuple(days_out),
        best_times=tuple(best_times),
        reschedule_count=reschedule_count,
        metadata={
            "weather_available": weather_status.available,
            "reschedule_count": reschedule_count,
            "min_improvement": min_improvement,
            "provider": weather_status.provider or "",
            "is_demo": weather_status.is_demo,
        },
        message=None
        if weather_status.available
        else "Phase 8 weather intelligence unavailable.",
    )


def _priority_pref(priority: PlacePriority) -> float:
    if priority is PlacePriority.MUST_VISIT:
        return 0.85
    if priority is PlacePriority.NICE_TO_HAVE:
        return 0.7
    return 0.55


def _slot_fits_day(
    *,
    day: ItineraryDay,
    index: int,
    candidate_start: datetime,
    candidate_end: datetime,
    place: Place,
    config: ScheduleRequestConfig,
) -> bool:
    if candidate_start.time() < config.day_start or candidate_end.time() > config.day_end:
        return False
    # Must still fit opening hours.
    slot = find_feasible_visit_slot(
        place=place,
        earliest_arrival=candidate_start,
        visit_minutes=int((candidate_end - candidate_start).total_seconds() / 60),
        day_end=config.day_end,
        allow_wait=False,
        max_wait_minutes=0,
        avoided_windows=config.avoided_windows if config.avoided_windows_hard else (),
        avoided_hard=config.avoided_windows_hard,
    )
    if slot is None or slot.arrival != candidate_start:
        return False
    # No overlap with neighboring stops (preserve order).
    if index > 0:
        prev = day.stops[index - 1]
        if candidate_start < prev.departure:
            return False
    if index + 1 < len(day.stops):
        nxt = day.stops[index + 1]
        if candidate_end > nxt.arrival:
            return False
    return True
