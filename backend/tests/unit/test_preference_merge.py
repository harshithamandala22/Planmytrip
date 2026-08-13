"""Explicit > LLM > default precedence."""

from __future__ import annotations

from app.domain.llm_preferences import (
    NaturalLanguagePreferences,
    PreferenceSource,
    WalkingTolerance,
)
from app.domain.planning import TripConstraints, TripObjective
from app.services.constraint_translator import translate_preferences
from app.services.preference_merger import merge_planner_inputs


def test_explicit_max_daily_travel_wins_over_llm() -> None:
    prefs = NaturalLanguagePreferences(
        max_daily_travel_time_minutes=90,
        walking_tolerance=WalkingTolerance.LOW,
    )
    translated = translate_preferences(prefs)
    merged = merge_planner_inputs(
        explicit_interests=None,
        explicit_objective=None,
        explicit_constraints=TripConstraints(max_daily_travel_time_minutes=120),
        translated=translated,
    )
    assert merged.constraints.max_daily_travel_time_minutes == 120
    assert (
        merged.provenance["max_daily_travel_time_minutes"].source
        is PreferenceSource.EXPLICIT
    )


def test_llm_used_when_explicit_absent() -> None:
    prefs = NaturalLanguagePreferences(
        interests=("HISTORY", "BEACH"),
        walking_tolerance=WalkingTolerance.LOW,
    )
    translated = translate_preferences(prefs)
    merged = merge_planner_inputs(
        explicit_interests=None,
        explicit_objective=None,
        explicit_constraints=TripConstraints(),
        translated=translated,
    )
    assert merged.interests == ("HISTORY", "BEACH")
    assert merged.provenance["interests"].source is PreferenceSource.LLM
    assert merged.objective is TripObjective.RELAXED


def test_explicit_interests_win() -> None:
    prefs = NaturalLanguagePreferences(interests=("BEACH",))
    translated = translate_preferences(prefs)
    merged = merge_planner_inputs(
        explicit_interests=["FOOD"],
        explicit_objective=TripObjective.BALANCED,
        explicit_constraints=TripConstraints(),
        translated=translated,
    )
    assert merged.interests == ("FOOD",)
    assert merged.provenance["interests"].source is PreferenceSource.EXPLICIT
    assert merged.provenance["objective"].source is PreferenceSource.EXPLICIT
