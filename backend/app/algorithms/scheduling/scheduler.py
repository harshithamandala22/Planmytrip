"""Deterministic multi-day itinerary scheduler (Phase 7).

Strategy:
1. Preserve Phase 5 relative order as the baseline sequence.
2. Greedy day packing by visit duration + approximate travel (not equal count split).
3. Per-day earliest-feasible-time scheduling with opening hours, wait, meals, breaks.
4. Drop optional places that do not fit; MUST VISIT failures → infeasible.
5. Validate daily limits and score the result.

Complexity (typical path):
- Day assignment: O(P · D) where P = places, D = days
- Per-day scheduling: O(P · W) window checks (W small, usually ≤ 3)
- Rebalance attempts: O(R · P · D) with small constant R (optional drop retries)
Overall practical: O(P · D · W · R) — polynomial, not exponential TSP.
"""

from __future__ import annotations

import time as time_mod
from collections.abc import Sequence
from dataclasses import dataclass
from datetime import date, datetime, timedelta

from app.algorithms.scheduling.opening_fit import find_feasible_visit_slot, place_open_on
from app.algorithms.scheduling.time_utils import add_minutes, combine, minutes_between
from app.algorithms.selection.scoring import estimate_place_cost, visit_duration_minutes
from app.domain.enums import PlacePriority
from app.domain.itinerary import (
    BreakSlot,
    ItineraryDay,
    ItineraryItemKind,
    ItineraryStop,
    ItinerarySummary,
    ItineraryTimelineItem,
    MealSlot,
    MealType,
    ScheduledItinerary,
    ScheduleScoreBreakdown,
    TravelSegment,
    UnscheduledPlace,
    WaitSegment,
)
from app.domain.opening_hours import DayOfWeek
from app.domain.place import Place
from app.domain.planning import (
    ConstraintSeverity,
    ConstraintType,
    ConstraintViolation,
    ExclusionReasonCode,
    FeasibilityResult,
    TripObjective,
)
from app.domain.route import RouteMatrix
from app.domain.scheduling import ScheduleRequestConfig


@dataclass(frozen=True, slots=True)
class SchedulablePlace:
    place: Place
    priority: PlacePriority


def schedule_itinerary(
    *,
    ordered: Sequence[SchedulablePlace],
    origin: Place,
    destination: Place | None,
    accommodation: Place | None,
    matrix: RouteMatrix,
    config: ScheduleRequestConfig,
    price_level_cost_unit: float,
    default_visit_duration_minutes: int,
) -> ScheduledItinerary:
    started = time_mod.perf_counter()
    days = _trip_dates(config.start_date, config.end_date)
    if not days:
        return _infeasible_empty(
            config,
            "Trip date range is empty.",
            ("Provide a valid start_date and end_date.",),
            started,
        )

    must_ids = {str(item.place.id) for item in ordered if item.priority is PlacePriority.MUST_VISIT}
    # Pre-check: MUST closed every trip day → infeasible.
    closed_must = _must_closed_all_days(ordered, days)
    if closed_must:
        return _must_infeasible(
            config,
            ordered,
            [
                ConstraintViolation(
                    constraint=ConstraintType.OPENING_HOURS,
                    severity=ConstraintSeverity.HARD,
                    limit="open on at least one trip day",
                    actual="closed all days",
                    explanation=(
                        f"{p.name} (MUST VISIT) is closed on every day of the trip."
                    ),
                    affected_place_ids=(str(p.id),),
                )
                for p in closed_must
            ],
            (
                "Add another day when the attraction is open.",
                "Change trip dates.",
                "Do not remove MUST VISIT — relax dates or day length instead.",
            ),
            started,
        )

    # Work list: try full ordered set; drop optionals from the end of failed attempts.
    work = list(ordered)
    unscheduled: list[UnscheduledPlace] = []
    last_day_fail_reason: str | None = None

    for _attempt in range(max(1, len(ordered) + 1)):
        assignments = _assign_days(
            work,
            days=days,
            matrix=matrix,
            origin=origin,
            accommodation=accommodation,
            config=config,
            default_visit_duration_minutes=default_visit_duration_minutes,
        )
        built = _build_days(
            assignments,
            days=days,
            origin=origin,
            destination=destination,
            accommodation=accommodation,
            matrix=matrix,
            config=config,
            price_level_cost_unit=price_level_cost_unit,
            default_visit_duration_minutes=default_visit_duration_minutes,
        )
        if built.ok:
            scheduled_ids = {s.place_id for day in built.days for s in day.stops}
            missing_must = must_ids - scheduled_ids
            if missing_must:
                # Should not happen if packing succeeded; treat as hard fail.
                last_day_fail_reason = "MUST VISIT places could not be scheduled."
                break

            feasibility = _evaluate_itinerary(
                built.days, config=config, must_ids=must_ids
            )
            score = _score_itinerary(built.days, config=config)
            elapsed_ms = (time_mod.perf_counter() - started) * 1000.0
            summary = _summary(config, built.days, unscheduled)
            return ScheduledItinerary(
                feasible=feasibility.feasible,
                days=tuple(built.days),
                summary=summary,
                unscheduled=tuple(unscheduled),
                feasibility=feasibility,
                score=score,
                relaxation_suggestions=feasibility.relaxation_suggestions,
                metadata={
                    "scheduler_algorithm": "GREEDY_DAY_PACK_EARLIEST_FEASIBLE",
                    "execution_time_ms": round(elapsed_ms, 3),
                    "candidate_count": len(ordered),
                    "scheduled_count": summary.scheduled_attractions,
                    "unscheduled_count": len(unscheduled),
                    "number_of_days": len(days),
                    "route_continuity_preserved": True,
                },
                message=None
                if feasibility.feasible
                else "Schedule built but hard constraints remain violated.",
            )

        # Drop one optional place that failed, preserving MUST and relative order.
        failed_id = built.failed_place_id
        failed_priority = built.failed_priority
        failed_reason = built.failed_reason or "No feasible slot."
        last_day_fail_reason = failed_reason

        if failed_id and failed_priority is PlacePriority.MUST_VISIT:
            return _must_infeasible(
                config,
                ordered,
                [
                    ConstraintViolation(
                        constraint=ConstraintType.OPENING_HOURS
                        if "open" in failed_reason.lower()
                        or "closed" in failed_reason.lower()
                        else ConstraintType.DAY_BOUNDARY,
                        severity=ConstraintSeverity.HARD,
                        limit="feasible schedule slot",
                        actual=failed_reason,
                        explanation=failed_reason,
                        affected_place_ids=(failed_id,),
                    )
                ],
                (
                    "Add another day.",
                    "Increase day length (earlier day_start / later day_end).",
                    "Increase max daily travel / distance limits.",
                    "Relax avoided hours.",
                    "Do not remove MUST VISIT automatically.",
                ),
                started,
                partial_unscheduled=unscheduled,
            )

        drop_index = _pick_optional_to_drop(work, failed_id)
        if drop_index is None:
            break
        dropped = work.pop(drop_index)
        unscheduled.append(
            UnscheduledPlace(
                place_id=str(dropped.place.id),
                place_name=dropped.place.name,
                priority=dropped.priority,
                reason_code=_reason_code(failed_reason).value,
                reason=failed_reason
                if failed_id == str(dropped.place.id)
                else (
                    f"Excluded to keep schedule feasible after conflict: {failed_reason}"
                ),
            )
        )

    return _must_infeasible(
        config,
        ordered,
        [
            ConstraintViolation(
                constraint=ConstraintType.MUST_VISIT,
                severity=ConstraintSeverity.HARD,
                limit="all MUST VISIT scheduled",
                actual=last_day_fail_reason or "no feasible itinerary",
                explanation=(
                    "No feasible itinerary satisfies all constraints for the "
                    "required MUST VISIT set."
                    + (f" Last conflict: {last_day_fail_reason}" if last_day_fail_reason else "")
                ),
            )
        ],
        (
            "Add another day.",
            "Increase day length.",
            "Increase daily travel limit.",
            "Relax avoided hours.",
            "Remove optional attractions (already attempted where possible).",
        ),
        started,
        partial_unscheduled=unscheduled,
    )


# --- internals -----------------------------------------------------------------


@dataclass
class _BuildResult:
    ok: bool
    days: list[ItineraryDay]
    failed_place_id: str | None = None
    failed_priority: PlacePriority | None = None
    failed_reason: str | None = None


def _trip_dates(start: date, end: date) -> list[date]:
    if end < start:
        return []
    out: list[date] = []
    cur = start
    while cur <= end:
        out.append(cur)
        cur += timedelta(days=1)
    return out


def _must_closed_all_days(
    ordered: Sequence[SchedulablePlace], days: Sequence[date]
) -> list[Place]:
    bad: list[Place] = []
    for item in ordered:
        if item.priority is not PlacePriority.MUST_VISIT:
            continue
        if not any(place_open_on(item.place, d) for d in days):
            bad.append(item.place)
    return bad


def _leg(
    matrix: RouteMatrix, from_id: str, to_id: str
) -> tuple[float, float]:
    if from_id == to_id:
        return 0.0, 0.0
    edge = matrix.leg(from_id, to_id)
    if edge is None:
        return 20.0, 5.0  # conservative fallback when edge missing
    return float(edge.travel_time_minutes), float(edge.distance_km)


def _assign_days(
    ordered: Sequence[SchedulablePlace],
    *,
    days: Sequence[date],
    matrix: RouteMatrix,
    origin: Place,
    accommodation: Place | None,
    config: ScheduleRequestConfig,
    default_visit_duration_minutes: int,
) -> list[list[SchedulablePlace]]:
    """Greedy pack preserving order; capacity from duration + travel, not equal count."""
    buckets: list[list[SchedulablePlace]] = [[] for _ in days]
    if not ordered:
        return buckets

    day_idx = 0
    start_place = accommodation or origin
    prev_id = str(start_place.id)
    load_minutes = 0.0
    load_travel = 0.0
    load_distance = 0.0

    # Soft capacity target leaves room for meals/breaks.
    soft_cap = max(60.0, config.available_minutes_per_day * 0.85)
    if config.objective is TripObjective.RELAXED:
        soft_cap = max(60.0, config.available_minutes_per_day * 0.70)

    max_per_day = config.max_attractions_per_day
    max_travel = config.max_daily_travel_time_minutes
    max_distance = config.max_daily_distance_km

    for item in ordered:
        place_id = str(item.place.id)
        visit = visit_duration_minutes(
            item.place, default_minutes=default_visit_duration_minutes
        )
        travel, dist = _leg(matrix, prev_id, place_id)
        # Prefer days where the place is open.
        while day_idx < len(days) - 1 and not place_open_on(item.place, days[day_idx]):
            day_idx += 1
            prev_id = str((accommodation or origin).id)
            load_minutes = 0.0
            load_travel = 0.0
            load_distance = 0.0
            travel, dist = _leg(matrix, prev_id, place_id)

        would_count = len(buckets[day_idx]) + 1
        would_minutes = load_minutes + travel + visit
        would_travel = load_travel + travel
        would_distance = load_distance + dist

        overflow = (
            (would_minutes > soft_cap and len(buckets[day_idx]) > 0)
            or (max_per_day is not None and would_count > max_per_day and len(buckets[day_idx]) > 0)
            or (
                max_travel is not None
                and would_travel > max_travel + 1e-9
                and len(buckets[day_idx]) > 0
            )
            or (
                max_distance is not None
                and would_distance > max_distance + 1e-9
                and len(buckets[day_idx]) > 0
            )
        )
        if overflow and day_idx < len(days) - 1:
            day_idx += 1
            prev_id = str((accommodation or origin).id)
            load_minutes = 0.0
            load_travel = 0.0
            load_distance = 0.0
            travel, dist = _leg(matrix, prev_id, place_id)
            would_minutes = travel + visit
            would_travel = travel
            would_distance = dist

        buckets[day_idx].append(item)
        load_minutes = would_minutes
        load_travel = would_travel
        load_distance = would_distance
        prev_id = place_id

    return buckets


def _build_days(
    assignments: Sequence[Sequence[SchedulablePlace]],
    *,
    days: Sequence[date],
    origin: Place,
    destination: Place | None,
    accommodation: Place | None,
    matrix: RouteMatrix,
    config: ScheduleRequestConfig,
    price_level_cost_unit: float,
    default_visit_duration_minutes: int,
) -> _BuildResult:
    built: list[ItineraryDay] = []
    for index, day in enumerate(days):
        is_last = index == len(days) - 1
        start_loc = accommodation or origin
        end_loc: Place | None
        if is_last and destination is not None:
            end_loc = destination
        elif config.return_to_accommodation and accommodation is not None:
            end_loc = accommodation
        else:
            end_loc = None

        day_result = _schedule_single_day(
            day_number=index + 1,
            day=day,
            places=list(assignments[index]),
            start_location=start_loc,
            end_location=end_loc,
            matrix=matrix,
            config=config,
            price_level_cost_unit=price_level_cost_unit,
            default_visit_duration_minutes=default_visit_duration_minutes,
        )
        if not day_result.ok:
            return _BuildResult(
                ok=False,
                days=[],
                failed_place_id=day_result.failed_place_id,
                failed_priority=day_result.failed_priority,
                failed_reason=day_result.failed_reason,
            )
        built.append(day_result.days[0])
    return _BuildResult(ok=True, days=built)


def _schedule_single_day(
    *,
    day_number: int,
    day: date,
    places: Sequence[SchedulablePlace],
    start_location: Place,
    end_location: Place | None,
    matrix: RouteMatrix,
    config: ScheduleRequestConfig,
    price_level_cost_unit: float,
    default_visit_duration_minutes: int,
) -> _BuildResult:
    cursor = combine(day, config.day_start)
    current = start_location
    stops: list[ItineraryStop] = []
    travels: list[TravelSegment] = []
    waits: list[WaitSegment] = []
    meals: list[MealSlot] = []
    breaks: list[BreakSlot] = []
    timeline: list[ItineraryTimelineItem] = []

    meals_done: set[MealType] = set()
    break_every = config.break_every_minutes
    if config.objective is TripObjective.RELAXED:
        break_every = max(60, int(break_every * 0.75))
    activity_since_break = 0.0

    for item in places:
        place = item.place
        place_id = str(place.id)
        visit = visit_duration_minutes(
            place, default_minutes=default_visit_duration_minutes
        )
        cost = estimate_place_cost(place, price_level_cost_unit=price_level_cost_unit)

        # Meal before travel if we are at/past a meal target.
        meal = _maybe_meal(cursor, day, config, meals_done)
        if meal is not None:
            meals.append(meal)
            meals_done.add(meal.meal_type)
            timeline.append(
                ItineraryTimelineItem(
                    kind=ItineraryItemKind.MEAL,
                    start=meal.start,
                    end=meal.end,
                    label=meal.meal_type.value.title(),
                    meal_type=meal.meal_type,
                    details=f"{meal.duration_minutes} min",
                )
            )
            cursor = meal.end
            activity_since_break = 0.0

        if activity_since_break >= break_every and config.break_duration_minutes > 0:
            br_start = cursor
            br_end = add_minutes(br_start, config.break_duration_minutes)
            if br_end.time() <= config.day_end:
                br = BreakSlot(
                    start=br_start,
                    end=br_end,
                    duration_minutes=config.break_duration_minutes,
                    reason=f"Break after ~{break_every} min of activity.",
                )
                breaks.append(br)
                timeline.append(
                    ItineraryTimelineItem(
                        kind=ItineraryItemKind.BREAK,
                        start=br.start,
                        end=br.end,
                        label="Break",
                        details=f"{br.duration_minutes} min",
                    )
                )
                cursor = br_end
                activity_since_break = 0.0

        travel_min, dist_km = _leg(matrix, str(current.id), place_id)
        depart_travel = cursor
        arrive_travel = add_minutes(depart_travel, travel_min)
        if travel_min > 1e-9:
            travels.append(
                TravelSegment(
                    from_place_id=str(current.id),
                    from_place_name=current.name,
                    to_place_id=place_id,
                    to_place_name=place.name,
                    departure=depart_travel,
                    arrival=arrive_travel,
                    travel_minutes=travel_min,
                    distance_km=dist_km,
                )
            )
            timeline.append(
                ItineraryTimelineItem(
                    kind=ItineraryItemKind.TRAVEL,
                    start=depart_travel,
                    end=arrive_travel,
                    label=f"Travel — {travel_min:.0f} min",
                    place_id=place_id,
                    place_name=place.name,
                    travel_minutes=travel_min,
                    distance_km=dist_km,
                )
            )

        if not place_open_on(place, day):
            return _BuildResult(
                ok=False,
                days=[],
                failed_place_id=place_id,
                failed_priority=item.priority,
                failed_reason=(
                    f"{place.name} is closed on {day.isoformat()} "
                    f"({DayOfWeek(day.weekday()).name})."
                ),
            )

        slot = find_feasible_visit_slot(
            place=place,
            earliest_arrival=arrive_travel,
            visit_minutes=visit,
            day_end=config.day_end,
            allow_wait=config.allow_wait_for_opening,
            max_wait_minutes=config.max_wait_minutes,
            avoided_windows=config.avoided_windows,
            avoided_hard=config.avoided_windows_hard,
        )
        if slot is None:
            return _BuildResult(
                ok=False,
                days=[],
                failed_place_id=place_id,
                failed_priority=item.priority,
                failed_reason=(
                    f"No feasible opening-hours window for {place.name} "
                    f"after arriving at {arrive_travel.strftime('%H:%M')} "
                    f"(visit {visit} min, day ends {config.day_end.strftime('%H:%M')})."
                ),
            )

        if slot.wait_minutes > 1e-9:
            wait = WaitSegment(
                place_id=place_id,
                place_name=place.name,
                start=arrive_travel,
                end=slot.arrival,
                wait_minutes=slot.wait_minutes,
                reason=slot.reason,
            )
            waits.append(wait)
            timeline.append(
                ItineraryTimelineItem(
                    kind=ItineraryItemKind.WAIT,
                    start=wait.start,
                    end=wait.end,
                    label=f"Wait — {wait.wait_minutes:.0f} min",
                    place_id=place_id,
                    place_name=place.name,
                    details=wait.reason,
                )
            )

        stop = ItineraryStop(
            place_id=place_id,
            place_name=place.name,
            priority=item.priority,
            arrival=slot.arrival,
            departure=slot.departure,
            visit_duration_minutes=visit,
            travel_from_previous_minutes=travel_min,
            distance_from_previous_km=dist_km,
            estimated_cost=cost,
            opening_hours_status=slot.status,
            scheduling_reason=slot.reason,
            waited_minutes=slot.wait_minutes,
        )
        stops.append(stop)
        timeline.append(
            ItineraryTimelineItem(
                kind=ItineraryItemKind.STOP,
                start=stop.arrival,
                end=stop.departure,
                label=stop.place_name,
                place_id=stop.place_id,
                place_name=stop.place_name,
                priority=stop.priority,
                visit_duration_minutes=stop.visit_duration_minutes,
                details=stop.priority.value,
            )
        )
        cursor = stop.departure
        current = place
        activity_since_break += travel_min + visit + slot.wait_minutes

    # End-of-day travel
    if end_location is not None and str(end_location.id) != str(current.id):
        travel_min, dist_km = _leg(matrix, str(current.id), str(end_location.id))
        depart_travel = cursor
        arrive_travel = add_minutes(depart_travel, travel_min)
        if arrive_travel.time() > config.day_end and places:
            # Soft: still record travel but flag day if hard over.
            pass
        travels.append(
            TravelSegment(
                from_place_id=str(current.id),
                from_place_name=current.name,
                to_place_id=str(end_location.id),
                to_place_name=end_location.name,
                departure=depart_travel,
                arrival=arrive_travel,
                travel_minutes=travel_min,
                distance_km=dist_km,
            )
        )
        timeline.append(
            ItineraryTimelineItem(
                kind=ItineraryItemKind.TRAVEL,
                start=depart_travel,
                end=arrive_travel,
                label=f"Travel — {travel_min:.0f} min",
                place_id=str(end_location.id),
                place_name=end_location.name,
                travel_minutes=travel_min,
                distance_km=dist_km,
            )
        )
        cursor = arrive_travel

    # Trailing meal if still pending and time remains (e.g. dinner).
    meal = _maybe_meal(cursor, day, config, meals_done)
    if meal is not None and meal.end.time() <= config.day_end:
        meals.append(meal)
        timeline.append(
            ItineraryTimelineItem(
                kind=ItineraryItemKind.MEAL,
                start=meal.start,
                end=meal.end,
                label=meal.meal_type.value.title(),
                meal_type=meal.meal_type,
                details=f"{meal.duration_minutes} min",
            )
        )
        cursor = meal.end

    total_visit = sum(s.visit_duration_minutes for s in stops)
    total_travel = sum(t.travel_minutes for t in travels)
    total_distance = sum(t.distance_km for t in travels)
    total_cost = sum(s.estimated_cost for s in stops)
    available = float(config.available_minutes_per_day) or 1.0
    utilization = min(1.0, (total_visit + total_travel) / available)

    day_violations: list[str] = []
    if config.max_daily_travel_time_minutes is not None and total_travel > (
        config.max_daily_travel_time_minutes + 1e-9
    ):
        day_violations.append(
            f"Daily travel {total_travel:.1f} min exceeds "
            f"{config.max_daily_travel_time_minutes:.1f} min."
        )
    if config.max_daily_distance_km is not None and total_distance > (
        config.max_daily_distance_km + 1e-9
    ):
        day_violations.append(
            f"Daily distance {total_distance:.2f} km exceeds "
            f"{config.max_daily_distance_km:.2f} km."
        )
    if config.max_attractions_per_day is not None and len(stops) > config.max_attractions_per_day:
        day_violations.append(
            f"Day has {len(stops)} attractions; max per day is "
            f"{config.max_attractions_per_day}."
        )

    # If daily hard limits fail and day has optionals, bubble failure on last optional.
    if day_violations:
        optional = next(
            (s for s in reversed(stops) if s.priority is not PlacePriority.MUST_VISIT),
            None,
        )
        if optional is not None:
            return _BuildResult(
                ok=False,
                days=[],
                failed_place_id=optional.place_id,
                failed_priority=optional.priority,
                failed_reason=day_violations[0],
            )
        # Only MUST on the day → hard infeasibility via caller.
        return _BuildResult(
            ok=False,
            days=[],
            failed_place_id=stops[-1].place_id if stops else None,
            failed_priority=PlacePriority.MUST_VISIT if stops else None,
            failed_reason=day_violations[0],
        )

    itinerary_day = ItineraryDay(
        day_number=day_number,
        date=day,
        start_time=config.day_start,
        end_time=config.day_end,
        start_location_id=str(start_location.id),
        start_location_name=start_location.name,
        end_location_id=str(end_location.id) if end_location else (
            str(stops[-1].place_id) if stops else str(start_location.id)
        ),
        end_location_name=end_location.name if end_location else (
            stops[-1].place_name if stops else start_location.name
        ),
        stops=tuple(stops),
        travel_segments=tuple(travels),
        waits=tuple(waits),
        meals=tuple(meals),
        breaks=tuple(breaks),
        timeline=tuple(sorted(timeline, key=lambda t: t.start)),
        total_visit_duration_minutes=total_visit,
        total_travel_duration_minutes=round(total_travel, 2),
        total_distance_km=round(total_distance, 3),
        total_cost=round(total_cost, 2),
        utilization=round(utilization, 3),
        feasible=True,
        violations=(),
    )
    return _BuildResult(ok=True, days=[itinerary_day])


def _maybe_meal(
    cursor: datetime,
    day: date,
    config: ScheduleRequestConfig,
    meals_done: set[MealType],
) -> MealSlot | None:
    clock = cursor.time()
    candidates: list[tuple[MealType, datetime, int]] = [
        (
            MealType.BREAKFAST,
            combine(day, config.meal_targets.breakfast),
            config.meal_durations.breakfast,
        ),
        (
            MealType.LUNCH,
            combine(day, config.meal_targets.lunch),
            config.meal_durations.lunch,
        ),
        (
            MealType.DINNER,
            combine(day, config.meal_targets.dinner),
            config.meal_durations.dinner,
        ),
    ]
    for meal_type, target, duration in candidates:
        if meal_type in meals_done or duration <= 0:
            continue
        # Insert when cursor is at/after target, or within 30 min before target
        # while still before day_end.
        if clock >= target.time() or minutes_between(cursor, target) <= 30:
            start = max(cursor, target) if clock < target.time() else cursor
            # If we're more than 2h past target, skip (missed).
            if minutes_between(target, start) > 120:
                meals_done.add(meal_type)
                continue
            end = add_minutes(start, duration)
            if end.time() > config.day_end:
                continue
            return MealSlot(
                meal_type=meal_type,
                start=start,
                end=end,
                duration_minutes=duration,
            )
    return None


def _pick_optional_to_drop(
    work: Sequence[SchedulablePlace], failed_id: str | None
) -> int | None:
    if failed_id:
        for i, item in enumerate(work):
            if str(item.place.id) == failed_id and item.priority is not PlacePriority.MUST_VISIT:
                return i
    # Drop lowest priority from the end (DISCOVERED before NICE).
    for i in range(len(work) - 1, -1, -1):
        if work[i].priority is PlacePriority.DISCOVERED:
            return i
    for i in range(len(work) - 1, -1, -1):
        if work[i].priority is PlacePriority.NICE_TO_HAVE:
            return i
    return None


def _reason_code(reason: str) -> ExclusionReasonCode:
    lower = reason.lower()
    if "closed" in lower or "opening" in lower:
        return ExclusionReasonCode.OPENING_HOURS
    if "travel" in lower:
        return ExclusionReasonCode.MAX_DAILY_TRAVEL
    if "distance" in lower:
        return ExclusionReasonCode.MAX_DAILY_DISTANCE
    if "avoid" in lower:
        return ExclusionReasonCode.AVOIDED_HOURS
    if "day" in lower or "boundary" in lower:
        return ExclusionReasonCode.DAY_BOUNDARY
    return ExclusionReasonCode.NO_DAY_CAPACITY


def _evaluate_itinerary(
    days: Sequence[ItineraryDay],
    *,
    config: ScheduleRequestConfig,
    must_ids: set[str],
) -> FeasibilityResult:
    violations: list[ConstraintViolation] = []
    suggestions: list[str] = []
    scheduled = {s.place_id for d in days for s in d.stops}
    missing = must_ids - scheduled
    if missing:
        violations.append(
            ConstraintViolation(
                constraint=ConstraintType.MUST_VISIT,
                severity=ConstraintSeverity.HARD,
                limit=len(must_ids),
                actual=len(must_ids) - len(missing),
                explanation="One or more MUST VISIT places were not scheduled.",
                affected_place_ids=tuple(sorted(missing)),
            )
        )
        suggestions.append("Add another day or extend day length.")

    for day in days:
        for stop in day.stops:
            if stop.arrival >= stop.departure:
                violations.append(
                    ConstraintViolation(
                        constraint=ConstraintType.DAY_BOUNDARY,
                        severity=ConstraintSeverity.HARD,
                        limit="arrival < departure",
                        actual=f"{stop.arrival.isoformat()} >= {stop.departure.isoformat()}",
                        explanation=f"Invalid times for {stop.place_name}.",
                        affected_place_ids=(stop.place_id,),
                    )
                )
            if stop.arrival.time() < config.day_start or stop.departure.time() > config.day_end:
                violations.append(
                    ConstraintViolation(
                        constraint=ConstraintType.DAY_BOUNDARY,
                        severity=ConstraintSeverity.HARD,
                        limit=f"{config.day_start}-{config.day_end}",
                        actual=f"{stop.arrival.time()}-{stop.departure.time()}",
                        explanation=f"{stop.place_name} scheduled outside day boundaries.",
                        affected_place_ids=(stop.place_id,),
                    )
                )
            if config.avoided_windows_hard:
                for aw in config.avoided_windows:
                    if aw.overlaps(stop.arrival.time(), stop.departure.time()):
                        violations.append(
                            ConstraintViolation(
                                constraint=ConstraintType.AVOIDED_HOURS,
                                severity=ConstraintSeverity.HARD,
                                limit=aw.as_label(),
                                actual=f"{stop.arrival.strftime('%H:%M')}-{stop.departure.strftime('%H:%M')}",
                                explanation=(
                                    f"{stop.place_name} overlaps avoided window "
                                    f"{aw.as_label()}."
                                ),
                                affected_place_ids=(stop.place_id,),
                            )
                        )

        if (
            config.max_daily_travel_time_minutes is not None
            and day.total_travel_duration_minutes
            > config.max_daily_travel_time_minutes + 1e-9
        ):
            violations.append(
                ConstraintViolation(
                    constraint=ConstraintType.MAX_DAILY_TRAVEL_TIME,
                    severity=ConstraintSeverity.HARD,
                    limit=config.max_daily_travel_time_minutes,
                    actual=day.total_travel_duration_minutes,
                    explanation=(
                        f"Day {day.day_number} travel "
                        f"{day.total_travel_duration_minutes:.1f} min exceeds limit."
                    ),
                )
            )
            suggestions.append("Increase max daily travel time.")

        if (
            config.max_daily_distance_km is not None
            and day.total_distance_km > config.max_daily_distance_km + 1e-9
        ):
            violations.append(
                ConstraintViolation(
                    constraint=ConstraintType.MAX_DAILY_DISTANCE,
                    severity=ConstraintSeverity.HARD,
                    limit=config.max_daily_distance_km,
                    actual=day.total_distance_km,
                    explanation=(
                        f"Day {day.day_number} distance {day.total_distance_km:.2f} km "
                        f"exceeds limit."
                    ),
                )
            )
            suggestions.append("Increase max daily distance.")

        if (
            config.min_attractions_per_day is not None
            and 0 < len(day.stops) < config.min_attractions_per_day
        ):
            violations.append(
                ConstraintViolation(
                    constraint=ConstraintType.MIN_ATTRACTIONS_PER_DAY,
                    severity=ConstraintSeverity.SOFT,
                    limit=config.min_attractions_per_day,
                    actual=len(day.stops),
                    explanation=(
                        f"Day {day.day_number} has only {len(day.stops)} attractions."
                    ),
                )
            )

    hard = [v for v in violations if v.severity is ConstraintSeverity.HARD]
    if hard:
        suggestions.extend(
            [
                "Add another day.",
                "Increase day length.",
                "Relax avoided hours.",
            ]
        )
    return FeasibilityResult(
        feasible=len(hard) == 0,
        violations=tuple(violations),
        relaxation_suggestions=tuple(dict.fromkeys(suggestions)),
    )


def _score_itinerary(
    days: Sequence[ItineraryDay], *, config: ScheduleRequestConfig
) -> ScheduleScoreBreakdown:
    w = config.schedule_weights
    if not days:
        return ScheduleScoreBreakdown(0, 0, 0, 0, 0, 0, 0, 0)

    stops = [s for d in days for s in d.stops]
    opening = sum(1.0 for s in stops if s.opening_hours_status != "UNKNOWN") / max(
        1, len(stops)
    )
    preferred_hits = 0
    preferred_total = max(1, len(stops))
    if config.preferred_windows:
        for s in stops:
            if any(
                pw.overlaps(s.arrival.time(), s.departure.time())
                for pw in config.preferred_windows
            ):
                preferred_hits += 1
        preferred = preferred_hits / preferred_total
    else:
        preferred = 0.5

    avoided_penalty = 0.0
    if config.avoided_windows:
        hits = sum(
            1
            for s in stops
            for aw in config.avoided_windows
            if aw.overlaps(s.arrival.time(), s.departure.time())
        )
        avoided_penalty = hits / preferred_total
    avoided = 1.0 - avoided_penalty

    utilization = sum(d.utilization for d in days) / len(days)
    # Prefer moderate utilization (not empty, not overloaded).
    utilization_score = 1.0 - abs(utilization - 0.7)

    travel = sum(d.total_travel_duration_minutes for d in days)
    visit = sum(d.total_visit_duration_minutes for d in days)
    travel_efficiency = visit / max(1.0, visit + travel)

    meals = sum(len(d.meals) for d in days)
    meal_compatibility = min(1.0, meals / max(1, len(days)))

    # Continuity: stops appear in non-decreasing day assignment order already by construction.
    continuity = 1.0

    total = (
        w.opening_hours * opening
        + w.preferred_hours * preferred
        + w.avoided_hours * avoided
        + w.utilization * utilization_score
        + w.travel_efficiency * travel_efficiency
        + w.meal_compatibility * meal_compatibility
        + w.continuity * continuity
    )
    return ScheduleScoreBreakdown(
        opening_hours=round(opening, 3),
        preferred_hours=round(preferred, 3),
        avoided_hours=round(avoided, 3),
        utilization=round(utilization_score, 3),
        travel_efficiency=round(travel_efficiency, 3),
        meal_compatibility=round(meal_compatibility, 3),
        continuity=round(continuity, 3),
        total=round(total, 3),
    )


def _summary(
    config: ScheduleRequestConfig,
    days: Sequence[ItineraryDay],
    unscheduled: Sequence[UnscheduledPlace],
) -> ItinerarySummary:
    return ItinerarySummary(
        start_date=config.start_date,
        end_date=config.end_date,
        number_of_days=len(days),
        total_distance_km=round(sum(d.total_distance_km for d in days), 3),
        total_travel_time_minutes=round(
            sum(d.total_travel_duration_minutes for d in days), 2
        ),
        total_visit_time_minutes=sum(d.total_visit_duration_minutes for d in days),
        total_cost=round(sum(d.total_cost for d in days), 2),
        scheduled_attractions=sum(len(d.stops) for d in days),
        unscheduled_attractions=len(unscheduled),
    )


def _infeasible_empty(
    config: ScheduleRequestConfig,
    message: str,
    suggestions: tuple[str, ...],
    started: float,
) -> ScheduledItinerary:
    elapsed_ms = (time_mod.perf_counter() - started) * 1000.0
    feasibility = FeasibilityResult(
        feasible=False,
        violations=(
            ConstraintViolation(
                constraint=ConstraintType.DAY_BOUNDARY,
                severity=ConstraintSeverity.HARD,
                limit="valid date range",
                actual=message,
                explanation=message,
            ),
        ),
        relaxation_suggestions=suggestions,
    )
    return ScheduledItinerary(
        feasible=False,
        days=(),
        summary=ItinerarySummary(
            start_date=config.start_date,
            end_date=config.end_date,
            number_of_days=0,
            total_distance_km=0.0,
            total_travel_time_minutes=0.0,
            total_visit_time_minutes=0,
            total_cost=0.0,
            scheduled_attractions=0,
            unscheduled_attractions=0,
        ),
        unscheduled=(),
        feasibility=feasibility,
        score=None,
        relaxation_suggestions=suggestions,
        metadata={
            "scheduler_algorithm": "GREEDY_DAY_PACK_EARLIEST_FEASIBLE",
            "execution_time_ms": round(elapsed_ms, 3),
            "candidate_count": 0,
            "scheduled_count": 0,
            "unscheduled_count": 0,
        },
        message=message,
    )


def _must_infeasible(
    config: ScheduleRequestConfig,
    ordered: Sequence[SchedulablePlace],
    violations: list[ConstraintViolation],
    suggestions: tuple[str, ...],
    started: float,
    partial_unscheduled: list[UnscheduledPlace] | None = None,
) -> ScheduledItinerary:
    elapsed_ms = (time_mod.perf_counter() - started) * 1000.0
    feasibility = FeasibilityResult(
        feasible=False,
        violations=tuple(violations),
        relaxation_suggestions=suggestions,
    )
    unscheduled = list(partial_unscheduled or [])
    return ScheduledItinerary(
        feasible=False,
        days=(),
        summary=ItinerarySummary(
            start_date=config.start_date,
            end_date=config.end_date,
            number_of_days=config.number_of_days,
            total_distance_km=0.0,
            total_travel_time_minutes=0.0,
            total_visit_time_minutes=0,
            total_cost=0.0,
            scheduled_attractions=0,
            unscheduled_attractions=len(unscheduled),
        ),
        unscheduled=tuple(unscheduled),
        feasibility=feasibility,
        score=None,
        relaxation_suggestions=suggestions,
        metadata={
            "scheduler_algorithm": "GREEDY_DAY_PACK_EARLIEST_FEASIBLE",
            "execution_time_ms": round(elapsed_ms, 3),
            "candidate_count": len(ordered),
            "scheduled_count": 0,
            "unscheduled_count": len(unscheduled),
            "number_of_days": config.number_of_days,
        },
        message="No feasible itinerary satisfies all constraints.",
    )
