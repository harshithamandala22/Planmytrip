"""Translate NaturalLanguagePreferences → existing TripConstraints / schedule fields."""

from __future__ import annotations

from dataclasses import dataclass

from app.config import Settings, get_settings
from app.domain.llm_preferences import (
    BreakFrequency,
    BudgetPreference,
    NaturalLanguagePreferences,
    TravelPace,
    WalkingTolerance,
)
from app.domain.planning import TripConstraints, TripObjective


@dataclass(frozen=True, slots=True)
class TranslatedConstraints:
    """Deterministic mapping from LLM prefs — no planning decisions beyond mapping."""

    preferences: NaturalLanguagePreferences
    constraints: TripConstraints
    objective: TripObjective | None
    preferred_hours: tuple[str, ...]
    avoided_hours: tuple[str, ...]
    break_every_minutes: int | None
    interests: tuple[str, ...]


def translate_preferences(
    prefs: NaturalLanguagePreferences,
    *,
    settings: Settings | None = None,
) -> TranslatedConstraints:
    cfg = settings or get_settings()

    preferred = tuple(w.as_range_string() for w in prefs.preferred_hours)
    avoided = list(w.as_range_string() for w in prefs.avoided_hours)
    for window in prefs.avoid_outdoor:
        s = window.as_range_string()
        if s not in avoided:
            avoided.append(s)

    objective = prefs.objective
    if objective is None and prefs.travel_pace is TravelPace.RELAXED:
        objective = TripObjective.RELAXED
    if objective is None and prefs.travel_pace is TravelPace.PACKED:
        objective = TripObjective.MAXIMUM_EXPERIENCES
    if objective is None and prefs.budget_preference is BudgetPreference.BUDGET_FRIENDLY:
        objective = TripObjective.BUDGET_FRIENDLY
    if objective is None and prefs.walking_tolerance is WalkingTolerance.LOW:
        # Low walking → relaxed qualitative objective (no invented minute caps)
        objective = TripObjective.RELAXED

    break_every: int | None = None
    if prefs.break_frequency is BreakFrequency.HIGH:
        break_every = cfg.break_every_minutes_high_freq
    elif prefs.break_frequency is BreakFrequency.LOW:
        break_every = cfg.break_every_minutes_low_freq
    elif prefs.break_frequency is BreakFrequency.MEDIUM:
        break_every = cfg.break_duration_minutes and cfg.break_every_minutes

    indoor = (
        prefs.indoor_outdoor_preference.value
        if prefs.indoor_outdoor_preference is not None
        else None
    )

    constraints = TripConstraints(
        max_budget=prefs.max_budget,
        max_attractions=prefs.max_attractions,
        max_daily_travel_time_minutes=prefs.max_daily_travel_time_minutes,
        max_daily_distance_km=prefs.max_daily_distance_km,
        preferred_hours=preferred,
        avoided_hours=tuple(avoided),
        indoor_outdoor_preference=indoor,
    )

    return TranslatedConstraints(
        preferences=prefs,
        constraints=constraints,
        objective=objective,
        preferred_hours=preferred,
        avoided_hours=tuple(avoided),
        break_every_minutes=break_every,
        interests=prefs.interests,
    )
