"""Itinerary explanation API DTOs (Phase 10)."""

from __future__ import annotations

from typing import Any

from pydantic import BaseModel, Field, model_validator

from app.api.v1.schemas.trips import TripPlanResponse, TripScheduleResponse
from app.api.v1.schemas.weather import WeatherAwareScheduleResponse
from app.domain.explanation import ItineraryExplanation


class DayExplanationResponse(BaseModel):
    day: int
    date: str | None = None
    summary: str
    highlights: list[str] = Field(default_factory=list)


class PlaceExplanationResponse(BaseModel):
    place_id: str
    place_name: str
    reason: str
    bullets: list[str] = Field(default_factory=list)


class ExclusionExplanationResponse(BaseModel):
    place_id: str
    place_name: str
    reason: str
    reason_code: str | None = None


class TripExplanationRequest(BaseModel):
    """Pass back an already-computed planning result to narrate.

    Prefer ``weather_aware`` (richest). ``schedule`` or ``plan`` alone also work.
    """

    weather_aware: WeatherAwareScheduleResponse | None = None
    schedule: TripScheduleResponse | None = None
    plan: TripPlanResponse | None = None
    preferences: dict[str, Any] | None = None

    @model_validator(mode="after")
    def require_source(self) -> TripExplanationRequest:
        if self.weather_aware is None and self.schedule is None and self.plan is None:
            raise ValueError(
                "Provide weather_aware, schedule, or plan as the explanation source."
            )
        return self


class TripExplanationResponse(BaseModel):
    overview: str
    days: list[DayExplanationResponse] = Field(default_factory=list)
    place_reasons: list[PlaceExplanationResponse] = Field(default_factory=list)
    selection_explanations: list[PlaceExplanationResponse] = Field(default_factory=list)
    exclusions: list[ExclusionExplanationResponse] = Field(default_factory=list)
    tradeoffs: list[str] = Field(default_factory=list)
    weather_notes: list[str] = Field(default_factory=list)
    scheduling_notes: list[str] = Field(default_factory=list)
    algorithm_notes: list[str] = Field(default_factory=list)
    llm_available: bool
    used_fallback: bool
    model: str | None = None
    provider: str | None = None
    prompt_version: str | None = None
    metadata: dict[str, Any] = Field(default_factory=dict)
    message: str | None = None

    @classmethod
    def from_domain(cls, explanation: ItineraryExplanation) -> TripExplanationResponse:
        meta = explanation.metadata
        message = None
        if meta.used_fallback:
            message = (
                "Showing a deterministic explanation because AI narration was "
                "unavailable or failed validation."
            )
        return cls(
            overview=explanation.overview,
            days=[
                DayExplanationResponse(
                    day=d.day,
                    date=d.date,
                    summary=d.summary,
                    highlights=list(d.highlights),
                )
                for d in explanation.days
            ],
            place_reasons=[
                PlaceExplanationResponse(
                    place_id=p.place_id,
                    place_name=p.place_name,
                    reason=p.reason,
                    bullets=list(p.bullets),
                )
                for p in explanation.place_reasons
            ],
            selection_explanations=[
                PlaceExplanationResponse(
                    place_id=p.place_id,
                    place_name=p.place_name,
                    reason=p.reason,
                    bullets=list(p.bullets),
                )
                for p in explanation.selection_explanations
            ],
            exclusions=[
                ExclusionExplanationResponse(
                    place_id=e.place_id,
                    place_name=e.place_name,
                    reason=e.reason,
                    reason_code=e.reason_code,
                )
                for e in explanation.exclusions
            ],
            tradeoffs=list(explanation.tradeoffs),
            weather_notes=list(explanation.weather_notes),
            scheduling_notes=list(explanation.scheduling_notes),
            algorithm_notes=list(explanation.algorithm_notes),
            llm_available=meta.llm_available,
            used_fallback=meta.used_fallback,
            model=meta.model,
            provider=meta.provider,
            prompt_version=meta.prompt_version,
            metadata={
                "provider": meta.provider,
                "model": meta.model,
                "prompt_version": meta.prompt_version,
                "latency_ms": meta.latency_ms,
                "success": meta.success,
                "validation_success": meta.validation_success,
                "grounding_success": meta.grounding_success,
                "retry_count": meta.retry_count,
                "used_fallback": meta.used_fallback,
                "failure_type": meta.failure_type,
                "is_demo": meta.is_demo,
                "explanation_types": list(meta.explanation_types),
            },
            message=message,
        )
