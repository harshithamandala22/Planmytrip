"""Strict JSON schema + Pydantic model for LLM preference extraction."""

from __future__ import annotations

from typing import Literal

from pydantic import BaseModel, ConfigDict, Field, ValidationInfo, field_validator

from app.algorithms.selection.interest import KNOWN_INTERESTS
from app.domain.llm_preferences import (
    BreakFrequency,
    BudgetPreference,
    HourWindow,
    IndoorOutdoorPreference,
    NaturalLanguagePreferences,
    SensitivityLevel,
    TravelPace,
    WalkingTolerance,
)
from app.domain.planning import TripObjective

InterestLiteral = Literal[
    "HISTORY",
    "BEACH",
    "FOOD",
    "CULTURE",
    "NATURE",
    "SHOPPING",
    "ART",
    "ARCHITECTURE",
    "ENTERTAINMENT",
    "MUSEUM",
    "TEMPLE",
    "PARK",
    "FAMILY",
    "RELIGION",
    "OUTDOORS",
    "INDOOR",
    "LANDMARK",
    "WALKING",
    "SCIENCE",
    "CAFE",
]

DaypartLiteral = Literal[
    "morning",
    "afternoon",
    "evening",
    "early_morning",
    "late_evening",
]

_KNOWN = frozenset(KNOWN_INTERESTS)


class HourWindowModel(BaseModel):
    model_config = ConfigDict(extra="forbid")

    start: str = Field(..., pattern=r"^([01]\d|2[0-3]):[0-5]\d$")
    end: str = Field(..., pattern=r"^([01]\d|2[0-3]):[0-5]\d$")

    @field_validator("end")
    @classmethod
    def end_after_start(cls, end: str, info: ValidationInfo) -> str:
        start = info.data.get("start")
        if start and end <= start:
            raise ValueError("end must be after start")
        return end


class LlmPreferencesModel(BaseModel):
    """Strict LLM output — forbid free-form extras."""

    model_config = ConfigDict(extra="forbid")

    interests: list[InterestLiteral] = Field(default_factory=list)
    walking_tolerance: WalkingTolerance | None = None
    travel_pace: TravelPace | None = None
    preferred_hours: list[HourWindowModel] = Field(default_factory=list)
    avoided_hours: list[HourWindowModel] = Field(default_factory=list)
    avoid_outdoor: list[HourWindowModel] = Field(default_factory=list)
    preferred_dayparts: list[DaypartLiteral] = Field(default_factory=list)
    avoided_dayparts: list[DaypartLiteral] = Field(default_factory=list)
    indoor_outdoor_preference: IndoorOutdoorPreference | None = None
    max_daily_travel_time_minutes: float | None = Field(default=None, ge=0, le=24 * 60)
    max_daily_distance_km: float | None = Field(default=None, ge=0, le=5000)
    max_attractions: int | None = Field(default=None, ge=0, le=100)
    max_budget: float | None = Field(default=None, ge=0, le=10_000_000)
    budget_preference: BudgetPreference | None = None
    objective: TripObjective | None = None
    break_frequency: BreakFrequency | None = None
    rain_sensitivity: SensitivityLevel | None = None
    heat_sensitivity: SensitivityLevel | None = None

    def to_domain(
        self,
        *,
        daypart_windows: dict[str, HourWindow],
    ) -> NaturalLanguagePreferences:
        preferred = [HourWindow(w.start, w.end) for w in self.preferred_hours]
        avoided = [HourWindow(w.start, w.end) for w in self.avoided_hours]
        avoid_outdoor = [HourWindow(w.start, w.end) for w in self.avoid_outdoor]

        for part in self.preferred_dayparts:
            window = daypart_windows.get(part)
            if window is not None:
                preferred.append(window)
        for part in self.avoided_dayparts:
            window = daypart_windows.get(part)
            if window is not None:
                avoided.append(window)

        interests = tuple(i for i in self.interests if i in _KNOWN)
        return NaturalLanguagePreferences(
            interests=interests,
            walking_tolerance=self.walking_tolerance,
            travel_pace=self.travel_pace,
            preferred_hours=tuple(preferred),
            avoided_hours=tuple(avoided),
            avoid_outdoor=tuple(avoid_outdoor),
            indoor_outdoor_preference=self.indoor_outdoor_preference,
            max_daily_travel_time_minutes=self.max_daily_travel_time_minutes,
            max_daily_distance_km=self.max_daily_distance_km,
            max_attractions=self.max_attractions,
            max_budget=self.max_budget,
            budget_preference=self.budget_preference,
            objective=self.objective,
            break_frequency=self.break_frequency,
            rain_sensitivity=self.rain_sensitivity,
            heat_sensitivity=self.heat_sensitivity,
        )


EXTRACTION_JSON_SCHEMA: dict[str, object] = {
    "type": "object",
    "additionalProperties": False,
    "properties": {
        "interests": {
            "type": "array",
            "items": {"type": "string", "enum": sorted(_KNOWN)},
        },
        "walking_tolerance": {
            "type": ["string", "null"],
            "enum": ["LOW", "MEDIUM", "HIGH", None],
        },
        "travel_pace": {
            "type": ["string", "null"],
            "enum": ["RELAXED", "MODERATE", "PACKED", None],
        },
        "preferred_hours": {
            "type": "array",
            "items": {
                "type": "object",
                "additionalProperties": False,
                "properties": {
                    "start": {"type": "string"},
                    "end": {"type": "string"},
                },
                "required": ["start", "end"],
            },
        },
        "avoided_hours": {
            "type": "array",
            "items": {
                "type": "object",
                "additionalProperties": False,
                "properties": {
                    "start": {"type": "string"},
                    "end": {"type": "string"},
                },
                "required": ["start", "end"],
            },
        },
        "avoid_outdoor": {
            "type": "array",
            "items": {
                "type": "object",
                "additionalProperties": False,
                "properties": {
                    "start": {"type": "string"},
                    "end": {"type": "string"},
                },
                "required": ["start", "end"],
            },
        },
        "preferred_dayparts": {
            "type": "array",
            "items": {
                "type": "string",
                "enum": [
                    "morning",
                    "afternoon",
                    "evening",
                    "early_morning",
                    "late_evening",
                ],
            },
        },
        "avoided_dayparts": {
            "type": "array",
            "items": {
                "type": "string",
                "enum": [
                    "morning",
                    "afternoon",
                    "evening",
                    "early_morning",
                    "late_evening",
                ],
            },
        },
        "indoor_outdoor_preference": {
            "type": ["string", "null"],
            "enum": ["INDOOR", "OUTDOOR", "BALANCED", None],
        },
        "max_daily_travel_time_minutes": {"type": ["number", "null"]},
        "max_daily_distance_km": {"type": ["number", "null"]},
        "max_attractions": {"type": ["integer", "null"]},
        "max_budget": {"type": ["number", "null"]},
        "budget_preference": {
            "type": ["string", "null"],
            "enum": ["BUDGET_FRIENDLY", "MODERATE", "PREMIUM", None],
        },
        "objective": {
            "type": ["string", "null"],
            "enum": [
                "BALANCED",
                "MINIMUM_TRAVEL",
                "MAXIMUM_EXPERIENCES",
                "BUDGET_FRIENDLY",
                "RELAXED",
                None,
            ],
        },
        "break_frequency": {
            "type": ["string", "null"],
            "enum": ["LOW", "MEDIUM", "HIGH", None],
        },
        "rain_sensitivity": {
            "type": ["string", "null"],
            "enum": ["LOW", "MEDIUM", "HIGH", None],
        },
        "heat_sensitivity": {
            "type": ["string", "null"],
            "enum": ["LOW", "MEDIUM", "HIGH", None],
        },
    },
    "required": [
        "interests",
        "walking_tolerance",
        "travel_pace",
        "preferred_hours",
        "avoided_hours",
        "avoid_outdoor",
        "preferred_dayparts",
        "avoided_dayparts",
        "indoor_outdoor_preference",
        "max_daily_travel_time_minutes",
        "max_daily_distance_km",
        "max_attractions",
        "max_budget",
        "budget_preference",
        "objective",
        "break_frequency",
        "rain_sensitivity",
        "heat_sensitivity",
    ],
}
