"""Helpers to merge optional natural-language preferences into trip requests."""

from __future__ import annotations

from typing import Any

from app.domain.llm_preferences import MergedPlannerInputs, SensitivityLevel
from app.domain.planning import TripConstraints, TripObjective
from app.services.preference_extraction_service import PreferenceExtractionService
from app.services.preference_merger import merge_planner_inputs, provenance_as_dict


def constraints_from_fields_set(
    payload: Any,
    *,
    constraints_attr: str = "constraints",
) -> TripConstraints:
    """Build TripConstraints using only fields present in the request JSON."""
    cons = getattr(payload, constraints_attr)
    fields = cons.model_fields_set

    def take(name: str):  # noqa: ANN202
        return getattr(cons, name) if name in fields else None

    preferred = tuple(cons.preferred_hours) if "preferred_hours" in fields else ()
    avoided = tuple(cons.avoided_hours) if "avoided_hours" in fields else ()
    indoor = take("indoor_outdoor_preference")
    return TripConstraints(
        max_budget=take("max_budget"),
        max_attractions=take("max_attractions"),
        min_attractions=take("min_attractions"),
        max_visit_duration_minutes=take("max_visit_duration_minutes"),
        max_total_travel_time_minutes=take("max_total_travel_time_minutes"),
        max_total_distance_km=take("max_total_distance_km"),
        max_daily_travel_time_minutes=take("max_daily_travel_time_minutes"),
        max_daily_distance_km=take("max_daily_distance_km"),
        preferred_hours=preferred,
        avoided_hours=avoided,
        indoor_outdoor_preference=indoor,
    )


async def merge_nl_if_present(
    payload: Any,
    *,
    extraction: PreferenceExtractionService,
    default_break_every: int | None = None,
) -> tuple[MergedPlannerInputs, dict[str, object]]:
    """If ``natural_language_preferences`` is set, extract + merge; else explicit-only."""
    nl = getattr(payload, "natural_language_preferences", None)
    fields = payload.model_fields_set

    explicit_objective = (
        payload.objective if "objective" in fields else None
    )
    explicit_interests = (
        list(payload.interests) if "interests" in fields else None
    )
    explicit_preferred = (
        list(payload.preferred_hours)
        if "preferred_hours" in fields
        else None
    )
    explicit_avoided = (
        list(payload.avoided_hours) if "avoided_hours" in fields else None
    )
    explicit_break = (
        payload.break_every_minutes
        if "break_every_minutes" in fields
        else None
    )
    rain = None
    heat = None
    if "rain_sensitivity" in fields:
        raw = payload.rain_sensitivity
        rain = SensitivityLevel(raw) if raw else None
    if "heat_sensitivity" in fields:
        raw = payload.heat_sensitivity
        heat = SensitivityLevel(raw) if raw else None

    explicit_constraints = constraints_from_fields_set(payload)
    translated = None
    llm_meta: dict[str, object] = {"llm_used": False}

    if nl and str(nl).strip():
        result = await extraction.extract(str(nl))
        translated = result.translated
        llm_meta = {
            "llm_used": True,
            "provider": result.metadata.provider,
            "model": result.metadata.model,
            "prompt_version": result.metadata.prompt_version,
            "latency_ms": result.metadata.latency_ms,
            "success": result.metadata.success,
            "validation_success": result.metadata.validation_success,
            "retry_count": result.metadata.retry_count,
            "llm_available": result.metadata.llm_available,
            "failure_type": result.metadata.failure_type,
            "is_demo": result.metadata.is_demo,
        }

    merged = merge_planner_inputs(
        explicit_interests=explicit_interests,
        explicit_objective=explicit_objective,
        explicit_constraints=explicit_constraints,
        explicit_preferred_hours=explicit_preferred,
        explicit_avoided_hours=explicit_avoided,
        explicit_break_every_minutes=explicit_break,
        explicit_rain_sensitivity=rain,
        explicit_heat_sensitivity=heat,
        translated=translated,
        default_objective=TripObjective.BALANCED,
        default_break_every_minutes=default_break_every,
    )
    llm_meta["preference_sources"] = provenance_as_dict(merged)
    return merged, llm_meta
