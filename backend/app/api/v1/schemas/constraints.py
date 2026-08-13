"""Natural-language constraint parsing DTOs (Phase 9)."""

from __future__ import annotations

from typing import Any

from pydantic import BaseModel, Field

from app.domain.llm_preferences import NaturalLanguagePreferences
from app.domain.planning import TripConstraints, TripObjective
from app.services.preference_extraction_service import PreferenceExtractionResult
from app.services.preference_merger import provenance_as_dict


class ConstraintParseRequest(BaseModel):
    text: str = Field(..., min_length=1, max_length=4000)


class HourWindowResponse(BaseModel):
    start: str
    end: str


class PreferencesResponse(BaseModel):
    interests: list[str] = Field(default_factory=list)
    walking_tolerance: str | None = None
    travel_pace: str | None = None
    preferred_hours: list[HourWindowResponse] = Field(default_factory=list)
    avoided_hours: list[HourWindowResponse] = Field(default_factory=list)
    avoid_outdoor: list[HourWindowResponse] = Field(default_factory=list)
    indoor_outdoor_preference: str | None = None
    max_daily_travel_time_minutes: float | None = None
    max_daily_distance_km: float | None = None
    max_attractions: int | None = None
    max_budget: float | None = None
    budget_preference: str | None = None
    objective: TripObjective | None = None
    break_frequency: str | None = None
    rain_sensitivity: str | None = None
    heat_sensitivity: str | None = None

    @classmethod
    def from_domain(cls, prefs: NaturalLanguagePreferences) -> PreferencesResponse:
        return cls(
            interests=list(prefs.interests),
            walking_tolerance=(
                prefs.walking_tolerance.value if prefs.walking_tolerance else None
            ),
            travel_pace=prefs.travel_pace.value if prefs.travel_pace else None,
            preferred_hours=[
                HourWindowResponse(start=w.start, end=w.end) for w in prefs.preferred_hours
            ],
            avoided_hours=[
                HourWindowResponse(start=w.start, end=w.end) for w in prefs.avoided_hours
            ],
            avoid_outdoor=[
                HourWindowResponse(start=w.start, end=w.end) for w in prefs.avoid_outdoor
            ],
            indoor_outdoor_preference=(
                prefs.indoor_outdoor_preference.value
                if prefs.indoor_outdoor_preference
                else None
            ),
            max_daily_travel_time_minutes=prefs.max_daily_travel_time_minutes,
            max_daily_distance_km=prefs.max_daily_distance_km,
            max_attractions=prefs.max_attractions,
            max_budget=prefs.max_budget,
            budget_preference=(
                prefs.budget_preference.value if prefs.budget_preference else None
            ),
            objective=prefs.objective,
            break_frequency=(
                prefs.break_frequency.value if prefs.break_frequency else None
            ),
            rain_sensitivity=(
                prefs.rain_sensitivity.value if prefs.rain_sensitivity else None
            ),
            heat_sensitivity=(
                prefs.heat_sensitivity.value if prefs.heat_sensitivity else None
            ),
        )


class ConstraintsSnippetResponse(BaseModel):
    max_budget: float | None = None
    max_attractions: int | None = None
    max_daily_travel_time_minutes: float | None = None
    max_daily_distance_km: float | None = None
    preferred_hours: list[str] = Field(default_factory=list)
    avoided_hours: list[str] = Field(default_factory=list)
    indoor_outdoor_preference: str | None = None
    objective: TripObjective | None = None
    interests: list[str] = Field(default_factory=list)
    break_every_minutes: int | None = None
    rain_sensitivity: str | None = None
    heat_sensitivity: str | None = None

    @classmethod
    def from_translated(
        cls,
        constraints: TripConstraints,
        *,
        objective: TripObjective | None,
        interests: tuple[str, ...],
        preferred_hours: tuple[str, ...],
        avoided_hours: tuple[str, ...],
        break_every_minutes: int | None,
        rain_sensitivity: str | None,
        heat_sensitivity: str | None,
    ) -> ConstraintsSnippetResponse:
        return cls(
            max_budget=constraints.max_budget,
            max_attractions=constraints.max_attractions,
            max_daily_travel_time_minutes=constraints.max_daily_travel_time_minutes,
            max_daily_distance_km=constraints.max_daily_distance_km,
            preferred_hours=list(preferred_hours),
            avoided_hours=list(avoided_hours),
            indoor_outdoor_preference=constraints.indoor_outdoor_preference,
            objective=objective,
            interests=list(interests),
            break_every_minutes=break_every_minutes,
            rain_sensitivity=rain_sensitivity,
            heat_sensitivity=heat_sensitivity,
        )


class ConstraintParseResponse(BaseModel):
    preferences: PreferencesResponse | None = None
    constraints: ConstraintsSnippetResponse | None = None
    llm_available: bool
    model: str | None = None
    provider: str | None = None
    prompt_version: str | None = None
    confidence: None = None  # not computed — kept null per Phase 9 contract
    metadata: dict[str, Any] = Field(default_factory=dict)
    message: str | None = None
    validation_errors: list[str] = Field(default_factory=list)

    @classmethod
    def from_result(cls, result: PreferenceExtractionResult) -> ConstraintParseResponse:
        meta = result.metadata
        prefs_resp = (
            PreferencesResponse.from_domain(result.preferences)
            if result.preferences is not None
            else None
        )
        cons_resp = None
        if result.translated is not None:
            t = result.translated
            cons_resp = ConstraintsSnippetResponse.from_translated(
                t.constraints,
                objective=t.objective,
                interests=t.interests,
                preferred_hours=t.preferred_hours,
                avoided_hours=t.avoided_hours,
                break_every_minutes=t.break_every_minutes,
                rain_sensitivity=(
                    t.preferences.rain_sensitivity.value
                    if t.preferences.rain_sensitivity
                    else None
                ),
                heat_sensitivity=(
                    t.preferences.heat_sensitivity.value
                    if t.preferences.heat_sensitivity
                    else None
                ),
            )
        message = None
        if not meta.success:
            if meta.failure_type == "llm_unavailable":
                message = (
                    "AI preference extraction unavailable. "
                    "You can still configure your preferences manually."
                )
            elif meta.failure_type in {"schema_validation", "validation_failed"}:
                message = "Could not understand preferences from that text. Try rephrasing."
            else:
                message = (
                    "AI preference extraction failed. "
                    "You can still configure your preferences manually."
                )
        return cls(
            preferences=prefs_resp,
            constraints=cons_resp,
            llm_available=meta.llm_available,
            model=meta.model,
            provider=meta.provider,
            prompt_version=meta.prompt_version,
            confidence=None,
            metadata={
                "provider": meta.provider,
                "model": meta.model,
                "prompt_version": meta.prompt_version,
                "latency_ms": meta.latency_ms,
                "success": meta.success,
                "validation_success": meta.validation_success,
                "retry_count": meta.retry_count,
                "failure_type": meta.failure_type,
                "is_demo": meta.is_demo,
            },
            message=message,
            validation_errors=result.validation_errors,
        )


class ProvenanceFieldResponse(BaseModel):
    value: Any = None
    source: str


def build_provenance_response(
    provenance: dict[str, dict[str, object]],
) -> dict[str, ProvenanceFieldResponse]:
    return {
        k: ProvenanceFieldResponse(value=v.get("value"), source=str(v.get("source")))
        for k, v in provenance.items()
    }


# Re-export helper for trip endpoints
__all__ = [
    "ConstraintParseRequest",
    "ConstraintParseResponse",
    "PreferencesResponse",
    "ConstraintsSnippetResponse",
    "build_provenance_response",
    "provenance_as_dict",
]
