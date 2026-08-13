"""Itinerary explanation endpoint (Phase 10)."""

from __future__ import annotations

from fastapi import APIRouter, Depends

from app.api.deps import get_itinerary_explanation_service
from app.api.v1.schemas.explanation import TripExplanationRequest, TripExplanationResponse
from app.services.itinerary_explanation_service import ItineraryExplanationService

router = APIRouter(prefix="/trips", tags=["explanation"])


@router.post("/explanation", response_model=TripExplanationResponse)
async def explain_itinerary(
    payload: TripExplanationRequest,
    service: ItineraryExplanationService = Depends(get_itinerary_explanation_service),
) -> TripExplanationResponse:
    """Narrate an already-computed plan. Never modifies the itinerary."""
    weather_aware = (
        payload.weather_aware.model_dump(mode="json")
        if payload.weather_aware is not None
        else None
    )
    schedule = (
        payload.schedule.model_dump(mode="json") if payload.schedule is not None else None
    )
    plan = payload.plan.model_dump(mode="json") if payload.plan is not None else None
    explanation = await service.explain_from_payloads(
        weather_aware=weather_aware,
        schedule=schedule,
        plan=plan,
        preferences=payload.preferences,
    )
    return TripExplanationResponse.from_domain(explanation)
