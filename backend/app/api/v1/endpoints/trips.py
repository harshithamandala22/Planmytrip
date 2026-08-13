"""Trip planning + scheduling endpoints (Phases 6–7, NL merge Phase 9)."""

from __future__ import annotations

from fastapi import APIRouter, Depends

from app.api.deps import (
    get_itinerary_scheduling_service,
    get_preference_extraction_service,
    get_trip_planning_service,
)
from app.api.v1.nl_merge import merge_nl_if_present
from app.api.v1.schemas.trips import (
    TripPlanRequest,
    TripPlanResponse,
    TripScheduleRequest,
    TripScheduleResponse,
)
from app.config import get_settings
from app.domain.planning import TripConstraints
from app.services.itinerary_scheduling_service import ItinerarySchedulingService
from app.services.preference_extraction_service import PreferenceExtractionService
from app.services.trip_planning_service import TripPlanningService

router = APIRouter(prefix="/trips", tags=["trips"])


@router.post("/plan", response_model=TripPlanResponse)
async def plan_trip(
    payload: TripPlanRequest,
    service: TripPlanningService = Depends(get_trip_planning_service),
    extraction: PreferenceExtractionService = Depends(get_preference_extraction_service),
) -> TripPlanResponse:
    merged, pref_meta = await merge_nl_if_present(payload, extraction=extraction)
    constraints = merged.constraints
    assert isinstance(constraints, TripConstraints)
    result = await service.plan(
        origin=payload.origin,
        must_visit=payload.must_visit,
        nice_to_have=payload.nice_to_have,
        discovered=payload.discovered,
        destination=payload.destination,
        constraints=constraints,
        objective=merged.objective,
        interests=list(merged.interests),
        tour_type=payload.tour_type,
        algorithm=payload.algorithm,
        discover_additional=payload.discover_additional,
    )
    return TripPlanResponse.from_result(result, preference_metadata=pref_meta)


@router.post("/schedule", response_model=TripScheduleResponse)
async def schedule_trip(
    payload: TripScheduleRequest,
    service: ItinerarySchedulingService = Depends(get_itinerary_scheduling_service),
    extraction: PreferenceExtractionService = Depends(get_preference_extraction_service),
) -> TripScheduleResponse:
    """Phase 6 selection + Phase 5 ordering + Phase 7 multi-day scheduling."""
    settings = get_settings()
    merged, pref_meta = await merge_nl_if_present(
        payload,
        extraction=extraction,
        default_break_every=settings.break_every_minutes,
    )
    constraints = merged.constraints
    assert isinstance(constraints, TripConstraints)
    break_every = (
        merged.break_every_minutes
        if merged.break_every_minutes is not None
        else payload.break_every_minutes
    )
    preferred = list(merged.preferred_hours) or payload.preferred_hours
    avoided = list(merged.avoided_hours) or payload.avoided_hours
    plan, itinerary = await service.schedule(
        origin=payload.origin,
        must_visit=payload.must_visit,
        nice_to_have=payload.nice_to_have,
        discovered=payload.discovered,
        destination=payload.destination,
        accommodation=payload.accommodation,
        constraints=constraints,
        objective=merged.objective,
        interests=list(merged.interests),
        tour_type=payload.tour_type,
        algorithm=payload.algorithm,
        discover_additional=payload.discover_additional,
        start_date=payload.start_date,
        end_date=payload.end_date,
        day_start=payload.day_start,
        day_end=payload.day_end,
        return_to_accommodation=payload.return_to_accommodation,
        meal_duration_minutes={
            "breakfast": payload.meal_duration_minutes.breakfast,
            "lunch": payload.meal_duration_minutes.lunch,
            "dinner": payload.meal_duration_minutes.dinner,
        },
        break_duration_minutes=payload.break_duration_minutes,
        break_every_minutes=break_every,
        preferred_hours=preferred,
        avoided_hours=avoided,
        avoided_hours_hard=payload.avoided_hours_hard,
        allow_wait_for_opening=payload.allow_wait_for_opening,
        max_daily_travel_time_minutes=(
            payload.max_daily_travel_time_minutes
            if "max_daily_travel_time_minutes" in payload.model_fields_set
            else constraints.max_daily_travel_time_minutes
        ),
        max_daily_distance_km=(
            payload.max_daily_distance_km
            if "max_daily_distance_km" in payload.model_fields_set
            else constraints.max_daily_distance_km
        ),
        max_attractions_per_day=payload.max_attractions_per_day,
        min_attractions_per_day=payload.min_attractions_per_day,
    )
    return TripScheduleResponse.from_results(
        plan, itinerary, preference_metadata=pref_meta
    )
