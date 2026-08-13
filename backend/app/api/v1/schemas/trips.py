"""Trip planning API DTOs (Phase 6)."""

from __future__ import annotations

from pydantic import BaseModel, Field

from app.api.v1.schemas.routes import MultiStopOptimizeResponse
from app.domain.enums import PlacePriority
from app.domain.itinerary import ScheduledItinerary
from app.domain.multi_stop import MultiStopAlgorithmName, TourType
from app.domain.planning import (
    TripConstraints,
    TripObjective,
    TripPlanResult,
)


class TripConstraintsRequest(BaseModel):
    max_budget: float | None = Field(default=None, ge=0)
    max_attractions: int | None = Field(default=None, ge=0)
    min_attractions: int | None = Field(default=None, ge=0)
    max_visit_duration_minutes: int | None = Field(default=None, ge=0)
    max_total_travel_time_minutes: float | None = Field(default=None, ge=0)
    max_total_distance_km: float | None = Field(default=None, ge=0)
    max_daily_travel_time_minutes: float | None = Field(default=None, ge=0)
    max_daily_distance_km: float | None = Field(default=None, ge=0)
    preferred_hours: list[str] = Field(default_factory=list)
    avoided_hours: list[str] = Field(default_factory=list)
    indoor_outdoor_preference: str | None = None


class TripPlanRequest(BaseModel):
    origin: str = Field(..., min_length=1)
    must_visit: list[str] = Field(default_factory=list)
    nice_to_have: list[str] = Field(default_factory=list)
    discovered: list[str] = Field(default_factory=list)
    destination: str | None = None
    constraints: TripConstraintsRequest = Field(default_factory=TripConstraintsRequest)
    objective: TripObjective = TripObjective.BALANCED
    interests: list[str] = Field(default_factory=list)
    tour_type: TourType = TourType.OPEN
    algorithm: MultiStopAlgorithmName = MultiStopAlgorithmName.AUTO
    discover_additional: bool = False
    natural_language_preferences: str | None = Field(
        default=None,
        max_length=4000,
        description="Optional NL text; LLM extracts structured prefs (Phase 9).",
    )
    rain_sensitivity: str | None = Field(default=None, description="LOW|MEDIUM|HIGH")
    heat_sensitivity: str | None = Field(default=None, description="LOW|MEDIUM|HIGH")


class ConstraintUsageResponse(BaseModel):
    limit: float | int | None = None
    used: float | int | None = None


class SelectedPlaceResponse(BaseModel):
    place_id: str
    place_name: str
    priority: PlacePriority
    score: float
    estimated_cost: float
    visit_duration_minutes: int


class ExcludedPlaceResponse(BaseModel):
    place_id: str
    place_name: str
    priority: PlacePriority
    reason_code: str
    reason: str
    score: float | None = None


class ConstraintViolationResponse(BaseModel):
    constraint: str
    severity: str
    limit: float | int | str | None = None
    actual: float | int | str | None = None
    explanation: str


class TripPlanResponse(BaseModel):
    feasible: bool
    objective: TripObjective
    selected_places: list[SelectedPlaceResponse]
    excluded_places: list[ExcludedPlaceResponse]
    route: MultiStopOptimizeResponse | None = None
    constraints: dict[str, ConstraintUsageResponse]
    violations: list[ConstraintViolationResponse] = Field(default_factory=list)
    selection_metadata: dict[str, str | int | float | bool] = Field(default_factory=dict)
    optimization_metadata: dict[str, str | int | float | bool] = Field(default_factory=dict)
    preference_metadata: dict[str, object] = Field(
        default_factory=dict,
        description="Phase 9 NL merge provenance / LLM extraction metadata.",
    )
    relaxation_suggestions: list[str] = Field(default_factory=list)
    message: str | None = None

    @classmethod
    def from_result(
        cls,
        result: TripPlanResult,
        *,
        preference_metadata: dict[str, object] | None = None,
    ) -> TripPlanResponse:
        return cls(
            feasible=result.feasible,
            objective=result.objective,
            selected_places=[
                SelectedPlaceResponse(
                    place_id=s.place_id,
                    place_name=s.place_name,
                    priority=s.priority,
                    score=s.score,
                    estimated_cost=s.estimated_cost,
                    visit_duration_minutes=s.visit_duration_minutes,
                )
                for s in result.selection.selected
            ],
            excluded_places=[
                ExcludedPlaceResponse(
                    place_id=e.place_id,
                    place_name=e.place_name,
                    priority=e.priority,
                    reason_code=e.reason_code.value,
                    reason=e.reason,
                    score=e.score,
                )
                for e in result.selection.excluded
            ],
            route=(
                MultiStopOptimizeResponse.from_route(result.route)
                if result.route is not None
                else None
            ),
            constraints={
                "budget": ConstraintUsageResponse(
                    limit=result.selection.budget.limit,
                    used=result.selection.budget.used,
                ),
                "attractions": ConstraintUsageResponse(
                    limit=result.selection.attractions.limit,
                    used=result.selection.attractions.used,
                ),
                "visit_duration": ConstraintUsageResponse(
                    limit=result.selection.visit_duration.limit,
                    used=result.selection.visit_duration.used,
                ),
                "travel_time": ConstraintUsageResponse(
                    limit=result.travel_time.limit, used=result.travel_time.used
                ),
                "distance": ConstraintUsageResponse(
                    limit=result.distance.limit, used=result.distance.used
                ),
            },
            violations=[
                ConstraintViolationResponse(
                    constraint=v.constraint.value,
                    severity=v.severity.value,
                    limit=v.limit,
                    actual=v.actual,
                    explanation=v.explanation,
                )
                for v in result.selection.feasibility.violations
            ],
            selection_metadata=dict(result.selection_metadata),
            optimization_metadata=dict(result.optimization_metadata),
            preference_metadata=dict(preference_metadata or {}),
            relaxation_suggestions=list(result.relaxation_suggestions),
            message=result.message,
        )


def constraints_from_request(payload: TripConstraintsRequest) -> TripConstraints:
    return TripConstraints(
        max_budget=payload.max_budget,
        max_attractions=payload.max_attractions,
        min_attractions=payload.min_attractions,
        max_visit_duration_minutes=payload.max_visit_duration_minutes,
        max_total_travel_time_minutes=payload.max_total_travel_time_minutes,
        max_total_distance_km=payload.max_total_distance_km,
        max_daily_travel_time_minutes=payload.max_daily_travel_time_minutes,
        max_daily_distance_km=payload.max_daily_distance_km,
        preferred_hours=tuple(payload.preferred_hours),
        avoided_hours=tuple(payload.avoided_hours),
        indoor_outdoor_preference=payload.indoor_outdoor_preference,
    )


class MealDurationsRequest(BaseModel):
    breakfast: int = Field(default=30, ge=0)
    lunch: int = Field(default=60, ge=0)
    dinner: int = Field(default=60, ge=0)


class TripScheduleRequest(BaseModel):
    origin: str = Field(..., min_length=1)
    must_visit: list[str] = Field(default_factory=list)
    nice_to_have: list[str] = Field(default_factory=list)
    discovered: list[str] = Field(default_factory=list)
    destination: str | None = None
    accommodation: str | None = None
    constraints: TripConstraintsRequest = Field(default_factory=TripConstraintsRequest)
    objective: TripObjective = TripObjective.BALANCED
    interests: list[str] = Field(default_factory=list)
    tour_type: TourType = TourType.OPEN
    algorithm: MultiStopAlgorithmName = MultiStopAlgorithmName.AUTO
    discover_additional: bool = False
    start_date: str = Field(..., min_length=8, description="ISO date YYYY-MM-DD")
    end_date: str = Field(..., min_length=8, description="ISO date YYYY-MM-DD")
    day_start: str = "09:00"
    day_end: str = "20:00"
    return_to_accommodation: bool = False
    meal_duration_minutes: MealDurationsRequest = Field(
        default_factory=MealDurationsRequest
    )
    break_duration_minutes: int = Field(default=20, ge=0)
    break_every_minutes: int = Field(default=180, ge=0)
    preferred_hours: list[str] = Field(default_factory=list)
    avoided_hours: list[str] = Field(default_factory=list)
    avoided_hours_hard: bool = True
    allow_wait_for_opening: bool = True
    max_daily_travel_time_minutes: float | None = Field(default=None, ge=0)
    max_daily_distance_km: float | None = Field(default=None, ge=0)
    max_attractions_per_day: int | None = Field(default=None, ge=0)
    min_attractions_per_day: int | None = Field(default=None, ge=0)
    natural_language_preferences: str | None = Field(default=None, max_length=4000)
    rain_sensitivity: str | None = None
    heat_sensitivity: str | None = None
    include_explanation: bool = Field(
        default=False,
        description="When true, attach Phase 10 narration after planning (optional).",
    )


class TimelineItemResponse(BaseModel):
    kind: str
    start: str
    end: str
    label: str
    place_id: str | None = None
    place_name: str | None = None
    priority: PlacePriority | None = None
    travel_minutes: float | None = None
    distance_km: float | None = None
    visit_duration_minutes: int | None = None
    meal_type: str | None = None
    details: str | None = None


class ItineraryStopResponse(BaseModel):
    place_id: str
    place_name: str
    priority: PlacePriority
    arrival: str
    departure: str
    visit_duration_minutes: int
    travel_from_previous_minutes: float
    distance_from_previous_km: float
    estimated_cost: float
    opening_hours_status: str
    scheduling_reason: str
    waited_minutes: float = 0.0


class ItineraryDayResponse(BaseModel):
    day: int
    date: str
    start_time: str
    end_time: str
    start_location_name: str
    end_location_name: str | None
    stops: list[ItineraryStopResponse]
    timeline: list[TimelineItemResponse]
    travel_time_minutes: float
    distance_km: float
    visit_time_minutes: int
    cost: float
    utilization: float
    feasible: bool


class ItinerarySummaryResponse(BaseModel):
    start_date: str
    end_date: str
    number_of_days: int
    total_travel_time_minutes: float
    total_distance_km: float
    total_visit_time_minutes: int
    total_cost: float
    scheduled_attractions: int
    unscheduled_attractions: int


class UnscheduledPlaceResponse(BaseModel):
    place_id: str
    place_name: str
    priority: PlacePriority
    reason_code: str
    reason: str


class ScheduleScoreResponse(BaseModel):
    opening_hours: float
    preferred_hours: float
    avoided_hours: float
    utilization: float
    travel_efficiency: float
    meal_compatibility: float
    continuity: float
    total: float


class TripScheduleResponse(BaseModel):
    feasible: bool
    plan: TripPlanResponse
    days: list[ItineraryDayResponse]
    summary: ItinerarySummaryResponse
    unscheduled: list[UnscheduledPlaceResponse]
    violations: list[ConstraintViolationResponse]
    relaxations: list[str]
    score: ScheduleScoreResponse | None = None
    scheduling_metadata: dict[str, str | int | float | bool] = Field(
        default_factory=dict
    )
    preference_metadata: dict[str, object] = Field(default_factory=dict)
    message: str | None = None

    @classmethod
    def from_results(
        cls,
        plan: TripPlanResult,
        itinerary: ScheduledItinerary,
        *,
        preference_metadata: dict[str, object] | None = None,
    ) -> TripScheduleResponse:
        return cls(
            feasible=itinerary.feasible,
            plan=TripPlanResponse.from_result(
                plan, preference_metadata=preference_metadata
            ),
            days=[
                ItineraryDayResponse(
                    day=d.day_number,
                    date=d.date.isoformat(),
                    start_time=d.start_time.strftime("%H:%M"),
                    end_time=d.end_time.strftime("%H:%M"),
                    start_location_name=d.start_location_name,
                    end_location_name=d.end_location_name,
                    stops=[
                        ItineraryStopResponse(
                            place_id=s.place_id,
                            place_name=s.place_name,
                            priority=s.priority,
                            arrival=s.arrival.isoformat(timespec="minutes"),
                            departure=s.departure.isoformat(timespec="minutes"),
                            visit_duration_minutes=s.visit_duration_minutes,
                            travel_from_previous_minutes=s.travel_from_previous_minutes,
                            distance_from_previous_km=s.distance_from_previous_km,
                            estimated_cost=s.estimated_cost,
                            opening_hours_status=s.opening_hours_status,
                            scheduling_reason=s.scheduling_reason,
                            waited_minutes=s.waited_minutes,
                        )
                        for s in d.stops
                    ],
                    timeline=[
                        TimelineItemResponse(
                            kind=t.kind.value,
                            start=t.start.isoformat(timespec="minutes"),
                            end=t.end.isoformat(timespec="minutes"),
                            label=t.label,
                            place_id=t.place_id,
                            place_name=t.place_name,
                            priority=t.priority,
                            travel_minutes=t.travel_minutes,
                            distance_km=t.distance_km,
                            visit_duration_minutes=t.visit_duration_minutes,
                            meal_type=t.meal_type.value if t.meal_type else None,
                            details=t.details,
                        )
                        for t in d.timeline
                    ],
                    travel_time_minutes=d.total_travel_duration_minutes,
                    distance_km=d.total_distance_km,
                    visit_time_minutes=d.total_visit_duration_minutes,
                    cost=d.total_cost,
                    utilization=d.utilization,
                    feasible=d.feasible,
                )
                for d in itinerary.days
            ],
            summary=ItinerarySummaryResponse(
                start_date=itinerary.summary.start_date.isoformat(),
                end_date=itinerary.summary.end_date.isoformat(),
                number_of_days=itinerary.summary.number_of_days,
                total_travel_time_minutes=itinerary.summary.total_travel_time_minutes,
                total_distance_km=itinerary.summary.total_distance_km,
                total_visit_time_minutes=itinerary.summary.total_visit_time_minutes,
                total_cost=itinerary.summary.total_cost,
                scheduled_attractions=itinerary.summary.scheduled_attractions,
                unscheduled_attractions=itinerary.summary.unscheduled_attractions,
            ),
            unscheduled=[
                UnscheduledPlaceResponse(
                    place_id=u.place_id,
                    place_name=u.place_name,
                    priority=u.priority,
                    reason_code=u.reason_code,
                    reason=u.reason,
                )
                for u in itinerary.unscheduled
            ],
            violations=[
                ConstraintViolationResponse(
                    constraint=v.constraint.value,
                    severity=v.severity.value,
                    limit=v.limit,
                    actual=v.actual,
                    explanation=v.explanation,
                )
                for v in itinerary.feasibility.violations
            ],
            relaxations=list(itinerary.relaxation_suggestions),
            score=(
                ScheduleScoreResponse(
                    opening_hours=itinerary.score.opening_hours,
                    preferred_hours=itinerary.score.preferred_hours,
                    avoided_hours=itinerary.score.avoided_hours,
                    utilization=itinerary.score.utilization,
                    travel_efficiency=itinerary.score.travel_efficiency,
                    meal_compatibility=itinerary.score.meal_compatibility,
                    continuity=itinerary.score.continuity,
                    total=itinerary.score.total,
                )
                if itinerary.score is not None
                else None
            ),
            scheduling_metadata=dict(itinerary.metadata),
            preference_metadata=dict(preference_metadata or {}),
            message=itinerary.message,
        )
