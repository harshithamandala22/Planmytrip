"""Weather inspection + weather-aware scheduling endpoints (Phases 8–10)."""

from __future__ import annotations

from fastapi import APIRouter, Depends, Query

from app.api.deps import (
    get_itinerary_explanation_service,
    get_preference_extraction_service,
    get_weather_aware_scheduling_service,
)
from app.api.v1.nl_merge import merge_nl_if_present
from app.api.v1.schemas.explanation import TripExplanationResponse
from app.api.v1.schemas.weather import (
    WeatherAwareScheduleRequest,
    WeatherAwareScheduleResponse,
    WeatherForecastResponse,
)
from app.config import get_settings
from app.core.logging import get_logger
from app.domain.planning import TripConstraints
from app.services.itinerary_explanation_service import ItineraryExplanationService
from app.services.preference_extraction_service import PreferenceExtractionService
from app.services.weather_aware_scheduling_service import WeatherAwareSchedulingService

logger = get_logger(__name__)

router = APIRouter(tags=["weather"])


@router.get("/weather", response_model=WeatherForecastResponse)
async def get_weather(
    latitude: float = Query(..., ge=-90, le=90),
    longitude: float = Query(..., ge=-180, le=180),
    start_date: str = Query(..., min_length=8),
    end_date: str | None = Query(default=None),
    service: WeatherAwareSchedulingService = Depends(get_weather_aware_scheduling_service),
) -> WeatherForecastResponse:
    forecast = await service.get_weather(
        latitude=latitude,
        longitude=longitude,
        start_date=start_date,
        end_date=end_date,
    )
    return WeatherForecastResponse.from_forecast(forecast)


@router.post("/trips/weather-aware-schedule", response_model=WeatherAwareScheduleResponse)
async def weather_aware_schedule(
    payload: WeatherAwareScheduleRequest,
    service: WeatherAwareSchedulingService = Depends(get_weather_aware_scheduling_service),
    extraction: PreferenceExtractionService = Depends(get_preference_extraction_service),
    explanation_service: ItineraryExplanationService = Depends(
        get_itinerary_explanation_service
    ),
) -> WeatherAwareScheduleResponse:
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
    result = await service.schedule_weather_aware(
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
        rain_sensitivity=merged.rain_sensitivity.value
        if merged.rain_sensitivity
        else None,
        heat_sensitivity=merged.heat_sensitivity.value
        if merged.heat_sensitivity
        else None,
    )
    response = WeatherAwareScheduleResponse.from_result(
        result, preference_metadata=pref_meta
    )

    # Optional Phase 10 narration — never fails the trip if explanation fails.
    if payload.include_explanation:
        try:
            explanation = await explanation_service.explain_from_payloads(
                weather_aware=response.model_dump(mode="json"),
            )
            response.explanation = TripExplanationResponse.from_domain(
                explanation
            ).model_dump(mode="json")
        except Exception as exc:  # noqa: BLE001
            logger.warning("optional_explanation_failed", error=str(exc))
            response.explanation = None

    return response
