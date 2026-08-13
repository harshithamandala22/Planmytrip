"""Phase 7: plan (Phase 6+5) then schedule a multi-day itinerary."""

from __future__ import annotations

from datetime import date

from app.algorithms.scheduling.scheduler import SchedulablePlace, schedule_itinerary
from app.config import Settings, get_settings
from app.core.exceptions import InfeasiblePlanError, NotFoundError, ValidationAppError
from app.core.logging import get_logger
from app.domain.enums import PlacePriority
from app.domain.itinerary import ScheduledItinerary
from app.domain.multi_stop import MultiStopAlgorithmName, TourType
from app.domain.place import Place
from app.domain.planning import TripConstraints, TripObjective, TripPlanResult
from app.domain.scheduling import (
    MealDurations,
    MealTargets,
    ScheduleRequestConfig,
    ScheduleWeights,
    parse_clock,
    parse_time_window,
)
from app.optimization.feasibility import FeasibilityEngine
from app.providers.routes.base import RouteProvider
from app.services.route_optimization_service import RouteOptimizationService
from app.services.trip_planning_service import TripPlanningService

logger = get_logger(__name__)


class ItinerarySchedulingService:
    def __init__(
        self,
        *,
        planning: TripPlanningService,
        route_optimization: RouteOptimizationService,
        route_provider: RouteProvider,
        settings: Settings | None = None,
    ) -> None:
        self._planning = planning
        self._route_optimization = route_optimization
        self._route_provider = route_provider
        self._settings = settings or get_settings()
        self._feasibility = FeasibilityEngine(
            price_level_cost_unit=self._settings.price_level_cost_unit,
            default_visit_duration_minutes=self._settings.default_visit_duration_minutes,
        )

    async def schedule(
        self,
        *,
        origin: str,
        must_visit: list[str] | None = None,
        nice_to_have: list[str] | None = None,
        discovered: list[str] | None = None,
        destination: str | None = None,
        accommodation: str | None = None,
        constraints: TripConstraints | None = None,
        objective: TripObjective | str = TripObjective.BALANCED,
        interests: list[str] | None = None,
        tour_type: TourType | str = TourType.OPEN,
        algorithm: MultiStopAlgorithmName | str = MultiStopAlgorithmName.AUTO,
        discover_additional: bool = False,
        start_date: date | str,
        end_date: date | str,
        day_start: str = "09:00",
        day_end: str = "20:00",
        return_to_accommodation: bool = False,
        meal_duration_minutes: dict[str, int] | None = None,
        meal_target_times: dict[str, str] | None = None,
        break_duration_minutes: int | None = None,
        break_every_minutes: int | None = None,
        preferred_hours: list[str] | None = None,
        avoided_hours: list[str] | None = None,
        avoided_hours_hard: bool = True,
        allow_wait_for_opening: bool = True,
        max_wait_minutes: float | None = None,
        max_daily_travel_time_minutes: float | None = None,
        max_daily_distance_km: float | None = None,
        max_attractions_per_day: int | None = None,
        min_attractions_per_day: int | None = None,
    ) -> tuple[TripPlanResult, ScheduledItinerary]:
        cons = constraints or TripConstraints()
        obj = TripObjective(str(objective).upper())

        plan = await self._planning.plan(
            origin=origin,
            must_visit=must_visit,
            nice_to_have=nice_to_have,
            discovered=discovered,
            destination=destination,
            constraints=cons,
            objective=obj,
            interests=interests,
            tour_type=tour_type,
            algorithm=algorithm,
            discover_additional=discover_additional,
        )

        if not plan.feasible or plan.route is None or not plan.route.feasible:
            raise InfeasiblePlanError(
                plan.message
                or "Selection/route planning is infeasible; cannot schedule.",
                details={
                    "stage": "planning",
                    "relaxation_suggestions": list(plan.relaxation_suggestions),
                },
            )

        config = self._build_config(
            start_date=start_date,
            end_date=end_date,
            day_start=day_start,
            day_end=day_end,
            accommodation_id=None,
            return_to_accommodation=return_to_accommodation,
            meal_duration_minutes=meal_duration_minutes,
            meal_target_times=meal_target_times,
            break_duration_minutes=break_duration_minutes,
            break_every_minutes=break_every_minutes,
            preferred_hours=preferred_hours or list(cons.preferred_hours),
            avoided_hours=avoided_hours or list(cons.avoided_hours),
            avoided_hours_hard=avoided_hours_hard,
            allow_wait_for_opening=allow_wait_for_opening,
            max_wait_minutes=max_wait_minutes,
            max_daily_travel_time_minutes=(
                max_daily_travel_time_minutes
                if max_daily_travel_time_minutes is not None
                else cons.max_daily_travel_time_minutes
            ),
            max_daily_distance_km=(
                max_daily_distance_km
                if max_daily_distance_km is not None
                else cons.max_daily_distance_km
            ),
            max_attractions_per_day=max_attractions_per_day,
            min_attractions_per_day=min_attractions_per_day,
            objective=obj,
            constraints=cons,
        )

        priority_by_id = {s.place_id: s.priority for s in plan.selection.selected}
        ordered_ids = list(plan.route.ordered_stops)
        if not ordered_ids:
            ordered_ids = [
                pid
                for pid in plan.route.route
                if pid != plan.route.origin_id and pid != plan.route.destination_id
            ]

        refs = [origin, *ordered_ids]
        if destination:
            refs.append(destination)
        if accommodation:
            refs.append(accommodation)

        places = await self._route_optimization.resolve_places(refs, min_places=1)
        by_key = self._index_places(places)

        origin_place = self._require_ref(origin, by_key)
        dest_place = self._require_ref(destination, by_key) if destination else None
        accom_place = (
            self._require_ref(accommodation, by_key) if accommodation else None
        )

        ordered: list[SchedulablePlace] = []
        for stop_id in ordered_ids:
            place = self._require_ref(stop_id, by_key)
            priority = priority_by_id.get(
                str(place.id), PlacePriority.DISCOVERED
            )
            ordered.append(SchedulablePlace(place=place, priority=priority))

        matrix_places = [origin_place, *[o.place for o in ordered]]
        if dest_place:
            matrix_places.append(dest_place)
        if accom_place:
            matrix_places.append(accom_place)
        matrix = await self._route_provider.build_matrix(
            list({str(p.id): p for p in matrix_places}.values())
        )

        itinerary = schedule_itinerary(
            ordered=ordered,
            origin=origin_place,
            destination=dest_place,
            accommodation=accom_place,
            matrix=matrix,
            config=config,
            price_level_cost_unit=self._settings.price_level_cost_unit,
            default_visit_duration_minutes=self._settings.default_visit_duration_minutes,
        )

        feasibility = self._feasibility.evaluate_itinerary(itinerary, config)
        itinerary = ScheduledItinerary(
            feasible=feasibility.feasible and itinerary.feasible,
            days=itinerary.days,
            summary=itinerary.summary,
            unscheduled=itinerary.unscheduled,
            feasibility=feasibility,
            score=itinerary.score,
            relaxation_suggestions=feasibility.relaxation_suggestions
            or itinerary.relaxation_suggestions,
            metadata=itinerary.metadata,
            message=itinerary.message,
        )

        if not itinerary.feasible and (
            not itinerary.days
            or any(v.constraint.value == "MUST_VISIT" for v in feasibility.violations)
            or any(
                v.severity.value == "HARD" and "MUST VISIT" in v.explanation
                for v in feasibility.violations
            )
        ):
            raise InfeasiblePlanError(
                itinerary.message
                or "No feasible itinerary satisfies all constraints.",
                details={
                    "stage": "scheduling",
                    "violations": [
                        {
                            "constraint": v.constraint.value,
                            "severity": v.severity.value,
                            "limit": v.limit,
                            "actual": v.actual,
                            "explanation": v.explanation,
                            "affected_place_ids": list(v.affected_place_ids),
                        }
                        for v in feasibility.violations
                    ],
                    "relaxation_suggestions": list(itinerary.relaxation_suggestions),
                },
            )

        logger.info(
            "itinerary_scheduled",
            feasible=itinerary.feasible,
            days=len(itinerary.days),
            scheduled=itinerary.summary.scheduled_attractions,
            unscheduled=itinerary.summary.unscheduled_attractions,
        )
        return plan, itinerary

    def _build_config(
        self,
        *,
        start_date: date | str,
        end_date: date | str,
        day_start: str,
        day_end: str,
        accommodation_id: str | None,
        return_to_accommodation: bool,
        meal_duration_minutes: dict[str, int] | None,
        meal_target_times: dict[str, str] | None,
        break_duration_minutes: int | None,
        break_every_minutes: int | None,
        preferred_hours: list[str],
        avoided_hours: list[str],
        avoided_hours_hard: bool,
        allow_wait_for_opening: bool,
        max_wait_minutes: float | None,
        max_daily_travel_time_minutes: float | None,
        max_daily_distance_km: float | None,
        max_attractions_per_day: int | None,
        min_attractions_per_day: int | None,
        objective: TripObjective,
        constraints: TripConstraints,
        rain_sensitivity_multiplier: float = 1.0,
        heat_sensitivity_multiplier: float = 1.0,
    ) -> ScheduleRequestConfig:
        try:
            sd = (
                start_date
                if isinstance(start_date, date)
                else date.fromisoformat(str(start_date))
            )
            ed = (
                end_date
                if isinstance(end_date, date)
                else date.fromisoformat(str(end_date))
            )
            ds = parse_clock(day_start)
            de = parse_clock(day_end)
        except ValueError as exc:
            raise ValidationAppError(str(exc)) from exc

        if ed < sd:
            raise ValidationAppError("end_date must be on or after start_date.")
        if de <= ds:
            raise ValidationAppError("day_end must be after day_start.")

        meals = meal_duration_minutes or {}
        targets = meal_target_times or {}
        try:
            preferred = tuple(
                parse_time_window(v) for v in preferred_hours if v.strip()
            )
            avoided = tuple(parse_time_window(v) for v in avoided_hours if v.strip())
            meal_targets = MealTargets(
                breakfast=parse_clock(targets["breakfast"])
                if "breakfast" in targets
                else MealTargets().breakfast,
                lunch=parse_clock(targets["lunch"])
                if "lunch" in targets
                else MealTargets().lunch,
                dinner=parse_clock(targets["dinner"])
                if "dinner" in targets
                else MealTargets().dinner,
            )
        except ValueError as exc:
            raise ValidationAppError(str(exc)) from exc

        return ScheduleRequestConfig(
            start_date=sd,
            end_date=ed,
            day_start=ds,
            day_end=de,
            accommodation_id=accommodation_id,
            return_to_accommodation=return_to_accommodation,
            meal_durations=MealDurations(
                breakfast=int(
                    meals.get("breakfast", self._settings.meal_breakfast_minutes)
                ),
                lunch=int(meals.get("lunch", self._settings.meal_lunch_minutes)),
                dinner=int(meals.get("dinner", self._settings.meal_dinner_minutes)),
            ),
            meal_targets=meal_targets,
            break_duration_minutes=(
                break_duration_minutes
                if break_duration_minutes is not None
                else self._settings.break_duration_minutes
            ),
            break_every_minutes=(
                break_every_minutes
                if break_every_minutes is not None
                else self._settings.break_every_minutes
            ),
            allow_wait_for_opening=allow_wait_for_opening,
            max_wait_minutes=(
                max_wait_minutes
                if max_wait_minutes is not None
                else self._settings.max_wait_for_opening_minutes
            ),
            preferred_windows=preferred,
            avoided_windows=avoided,
            avoided_windows_hard=avoided_hours_hard,
            max_daily_travel_time_minutes=max_daily_travel_time_minutes,
            max_daily_distance_km=max_daily_distance_km,
            max_attractions_per_day=max_attractions_per_day,
            min_attractions_per_day=min_attractions_per_day,
            objective=objective,
            constraints=constraints,
            schedule_weights=ScheduleWeights(
                opening_hours=self._settings.schedule_weight_opening_hours,
                preferred_hours=self._settings.schedule_weight_preferred_hours,
                avoided_hours=self._settings.schedule_weight_avoided_hours,
                utilization=self._settings.schedule_weight_utilization,
                travel_efficiency=self._settings.schedule_weight_travel_efficiency,
                meal_compatibility=self._settings.schedule_weight_meal_compatibility,
                continuity=self._settings.schedule_weight_continuity,
            ),
            rain_sensitivity_multiplier=rain_sensitivity_multiplier,
            heat_sensitivity_multiplier=heat_sensitivity_multiplier,
        )

    @staticmethod
    def _index_places(places: list[Place]) -> dict[str, Place]:
        index: dict[str, Place] = {}
        for place in places:
            index[str(place.id)] = place
            index[place.provider_place_id] = place
            index[place.name.strip().lower()] = place
        return index

    @staticmethod
    def _require_ref(ref: str, index: dict[str, Place]) -> Place:
        key = ref.strip()
        place = index.get(key) or index.get(key.lower())
        if place is None:
            raise NotFoundError(
                f"Place reference '{ref}' could not be resolved.",
                details={"ref": ref},
            )
        return place
