"""Feasibility engine for Phase 6/7 hard/soft constraint evaluation."""

from __future__ import annotations

from collections.abc import Sequence

from app.algorithms.selection.scoring import estimate_place_cost, visit_duration_minutes
from app.domain.itinerary import ItineraryDay, ScheduledItinerary
from app.domain.multi_stop import MultiStopRoute
from app.domain.place import Place
from app.domain.planning import (
    ConstraintSeverity,
    ConstraintType,
    ConstraintViolation,
    FeasibilityResult,
    TripConstraints,
)
from app.domain.scheduling import ScheduleRequestConfig


class FeasibilityEngine:
    def __init__(
        self,
        *,
        price_level_cost_unit: float,
        default_visit_duration_minutes: int,
    ) -> None:
        self._price_unit = price_level_cost_unit
        self._default_duration = default_visit_duration_minutes

    def place_cost(self, place: Place) -> float:
        return estimate_place_cost(place, price_level_cost_unit=self._price_unit)

    def place_duration(self, place: Place) -> int:
        return visit_duration_minutes(place, default_minutes=self._default_duration)

    def evaluate_place_set(
        self,
        places: Sequence[Place],
        constraints: TripConstraints,
        *,
        treat_as_must_set: bool = False,
    ) -> FeasibilityResult:
        violations: list[ConstraintViolation] = []
        suggestions: list[str] = []

        count = len(places)
        total_cost = sum(self.place_cost(p) for p in places)
        total_duration = sum(self.place_duration(p) for p in places)
        ids = tuple(str(p.id) for p in places)

        if constraints.max_attractions is not None and count > constraints.max_attractions:
            violations.append(
                ConstraintViolation(
                    constraint=ConstraintType.MAX_ATTRACTIONS,
                    severity=ConstraintSeverity.HARD,
                    limit=constraints.max_attractions,
                    actual=count,
                    explanation=(
                        f"Selected {count} attractions but maximum allowed is "
                        f"{constraints.max_attractions}."
                        + (
                            " The MUST VISIT set alone exceeds the maximum attraction constraint."
                            if treat_as_must_set
                            else ""
                        )
                    ),
                    affected_place_ids=ids,
                )
            )
            if treat_as_must_set:
                suggestions.append("Increase maximum attractions.")
                suggestions.append("Move some MUST VISIT places to NICE TO HAVE.")

        if constraints.max_budget is not None and total_cost > constraints.max_budget + 1e-9:
            violations.append(
                ConstraintViolation(
                    constraint=ConstraintType.MAX_BUDGET,
                    severity=ConstraintSeverity.HARD,
                    limit=constraints.max_budget,
                    actual=round(total_cost, 2),
                    explanation=(
                        f"Estimated visit cost {total_cost:.2f} exceeds budget "
                        f"{constraints.max_budget:.2f}."
                        + (
                            " Required places alone exceed the budget."
                            if treat_as_must_set
                            else ""
                        )
                    ),
                    affected_place_ids=ids,
                )
            )
            if treat_as_must_set:
                suggestions.append("Increase the budget.")
                suggestions.append("Remove or reclassify expensive MUST VISIT places.")

        if (
            constraints.max_visit_duration_minutes is not None
            and total_duration > constraints.max_visit_duration_minutes
        ):
            violations.append(
                ConstraintViolation(
                    constraint=ConstraintType.MAX_VISIT_DURATION,
                    severity=ConstraintSeverity.HARD,
                    limit=constraints.max_visit_duration_minutes,
                    actual=total_duration,
                    explanation=(
                        f"Total visit duration {total_duration} min exceeds limit "
                        f"{constraints.max_visit_duration_minutes} min."
                    ),
                    affected_place_ids=ids,
                )
            )
            if treat_as_must_set:
                suggestions.append("Extend available visit time.")
                suggestions.append("Reduce MUST VISIT places with long durations.")

        if (
            constraints.min_attractions is not None
            and count < constraints.min_attractions
            and not treat_as_must_set
        ):
            violations.append(
                ConstraintViolation(
                    constraint=ConstraintType.MIN_ATTRACTIONS,
                    severity=ConstraintSeverity.SOFT,
                    limit=constraints.min_attractions,
                    actual=count,
                    explanation=(
                        f"Only {count} attractions selected; minimum requested is "
                        f"{constraints.min_attractions}."
                    ),
                    affected_place_ids=ids,
                )
            )
            suggestions.append("Add more NICE TO HAVE or discovered places.")
            suggestions.append("Relax max budget / travel limits to fit more attractions.")

        hard = [v for v in violations if v.severity is ConstraintSeverity.HARD]
        return FeasibilityResult(
            feasible=len(hard) == 0,
            violations=tuple(violations),
            relaxation_suggestions=tuple(dict.fromkeys(suggestions)),
        )

    def evaluate_route(
        self,
        route: MultiStopRoute,
        constraints: TripConstraints,
        selected_places: Sequence[Place],
    ) -> FeasibilityResult:
        base = self.evaluate_place_set(selected_places, constraints)
        violations = list(base.violations)
        suggestions = list(base.relaxation_suggestions)

        if (
            constraints.max_total_travel_time_minutes is not None
            and route.feasible
            and route.total_travel_time_minutes
            > constraints.max_total_travel_time_minutes + 1e-9
        ):
            violations.append(
                ConstraintViolation(
                    constraint=ConstraintType.MAX_TOTAL_TRAVEL_TIME,
                    severity=ConstraintSeverity.HARD,
                    limit=constraints.max_total_travel_time_minutes,
                    actual=round(route.total_travel_time_minutes, 2),
                    explanation=(
                        f"Optimized route travel time "
                        f"{route.total_travel_time_minutes:.1f} min exceeds limit "
                        f"{constraints.max_total_travel_time_minutes:.1f} min."
                    ),
                )
            )
            suggestions.append("Remove distant optional attractions.")
            suggestions.append("Increase max total travel time.")

        if (
            constraints.max_total_distance_km is not None
            and route.feasible
            and route.total_distance_km > constraints.max_total_distance_km + 1e-9
        ):
            violations.append(
                ConstraintViolation(
                    constraint=ConstraintType.MAX_TOTAL_DISTANCE,
                    severity=ConstraintSeverity.HARD,
                    limit=constraints.max_total_distance_km,
                    actual=round(route.total_distance_km, 2),
                    explanation=(
                        f"Optimized route distance {route.total_distance_km:.2f} km "
                        f"exceeds limit {constraints.max_total_distance_km:.2f} km."
                    ),
                )
            )
            suggestions.append("Prefer closer optional attractions.")
            suggestions.append("Increase max total distance.")

        hard = [v for v in violations if v.severity is ConstraintSeverity.HARD]
        return FeasibilityResult(
            feasible=len(hard) == 0,
            violations=tuple(violations),
            relaxation_suggestions=tuple(dict.fromkeys(suggestions)),
        )

    def evaluate_itinerary(
        self,
        itinerary: ScheduledItinerary,
        config: ScheduleRequestConfig,
    ) -> FeasibilityResult:
        """Validate a Phase 7 schedule (opening hours already enforced by scheduler)."""
        violations = list(itinerary.feasibility.violations)
        suggestions = list(itinerary.feasibility.relaxation_suggestions)

        for day in itinerary.days:
            violations.extend(self._day_limit_violations(day, config))

        if (
            config.constraints.max_budget is not None
            and itinerary.summary.total_cost > config.constraints.max_budget + 1e-9
        ):
            violations.append(
                ConstraintViolation(
                    constraint=ConstraintType.MAX_BUDGET,
                    severity=ConstraintSeverity.HARD,
                    limit=config.constraints.max_budget,
                    actual=itinerary.summary.total_cost,
                    explanation=(
                        f"Scheduled cost {itinerary.summary.total_cost:.2f} exceeds "
                        f"budget {config.constraints.max_budget:.2f}."
                    ),
                )
            )
            suggestions.append("Increase budget or drop optional attractions.")

        hard = [v for v in violations if v.severity is ConstraintSeverity.HARD]
        return FeasibilityResult(
            feasible=len(hard) == 0,
            violations=tuple(violations),
            relaxation_suggestions=tuple(dict.fromkeys(suggestions)),
        )

    def _day_limit_violations(
        self, day: ItineraryDay, config: ScheduleRequestConfig
    ) -> list[ConstraintViolation]:
        out: list[ConstraintViolation] = []
        max_travel = (
            config.max_daily_travel_time_minutes
            if config.max_daily_travel_time_minutes is not None
            else config.constraints.max_daily_travel_time_minutes
        )
        max_distance = (
            config.max_daily_distance_km
            if config.max_daily_distance_km is not None
            else config.constraints.max_daily_distance_km
        )
        if max_travel is not None and day.total_travel_duration_minutes > max_travel + 1e-9:
            out.append(
                ConstraintViolation(
                    constraint=ConstraintType.MAX_DAILY_TRAVEL_TIME,
                    severity=ConstraintSeverity.HARD,
                    limit=max_travel,
                    actual=day.total_travel_duration_minutes,
                    explanation=(
                        f"Day {day.day_number} travel "
                        f"{day.total_travel_duration_minutes:.1f} min exceeds "
                        f"{max_travel:.1f} min."
                    ),
                )
            )
        if max_distance is not None and day.total_distance_km > max_distance + 1e-9:
            out.append(
                ConstraintViolation(
                    constraint=ConstraintType.MAX_DAILY_DISTANCE,
                    severity=ConstraintSeverity.HARD,
                    limit=max_distance,
                    actual=day.total_distance_km,
                    explanation=(
                        f"Day {day.day_number} distance {day.total_distance_km:.2f} km "
                        f"exceeds {max_distance:.2f} km."
                    ),
                )
            )
        return out
