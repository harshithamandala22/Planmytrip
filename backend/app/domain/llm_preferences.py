"""Natural-language preference domain models (Phase 9).

The LLM interprets language into these structures. Deterministic engines
consume translated TripConstraints / schedule fields — never LLM itineraries.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from enum import StrEnum

from app.domain.planning import TripObjective


class WalkingTolerance(StrEnum):
    LOW = "LOW"
    MEDIUM = "MEDIUM"
    HIGH = "HIGH"


class TravelPace(StrEnum):
    RELAXED = "RELAXED"
    MODERATE = "MODERATE"
    PACKED = "PACKED"


class IndoorOutdoorPreference(StrEnum):
    INDOOR = "INDOOR"
    OUTDOOR = "OUTDOOR"
    BALANCED = "BALANCED"


class BudgetPreference(StrEnum):
    BUDGET_FRIENDLY = "BUDGET_FRIENDLY"
    MODERATE = "MODERATE"
    PREMIUM = "PREMIUM"


class SensitivityLevel(StrEnum):
    LOW = "LOW"
    MEDIUM = "MEDIUM"
    HIGH = "HIGH"


class BreakFrequency(StrEnum):
    LOW = "LOW"
    MEDIUM = "MEDIUM"
    HIGH = "HIGH"


class PreferenceSource(StrEnum):
    EXPLICIT = "EXPLICIT"
    LLM = "LLM"
    DEFAULT = "DEFAULT"


@dataclass(frozen=True, slots=True)
class HourWindow:
    """Clock window ``HH:MM``–``HH:MM`` (validated elsewhere)."""

    start: str
    end: str

    def as_range_string(self) -> str:
        return f"{self.start}-{self.end}"


@dataclass(frozen=True, slots=True)
class NaturalLanguagePreferences:
    """Structured preferences the LLM may extract.

    Only fields that map onto existing planner/scheduler/weather capabilities.
    """

    interests: tuple[str, ...] = ()
    walking_tolerance: WalkingTolerance | None = None
    travel_pace: TravelPace | None = None
    preferred_hours: tuple[HourWindow, ...] = ()
    avoided_hours: tuple[HourWindow, ...] = ()
    avoid_outdoor: tuple[HourWindow, ...] = ()
    indoor_outdoor_preference: IndoorOutdoorPreference | None = None
    max_daily_travel_time_minutes: float | None = None
    max_daily_distance_km: float | None = None
    max_attractions: int | None = None
    max_budget: float | None = None
    budget_preference: BudgetPreference | None = None
    objective: TripObjective | None = None
    break_frequency: BreakFrequency | None = None
    rain_sensitivity: SensitivityLevel | None = None
    heat_sensitivity: SensitivityLevel | None = None


@dataclass(frozen=True, slots=True)
class FieldProvenance:
    value: object
    source: PreferenceSource


@dataclass(frozen=True, slots=True)
class MergedPlannerInputs:
    """Explicit > LLM > default merge result for the deterministic planner."""

    interests: tuple[str, ...]
    objective: TripObjective
    constraints: object  # TripConstraints — typed loosely to avoid cycles
    preferred_hours: tuple[str, ...]
    avoided_hours: tuple[str, ...]
    break_every_minutes: int | None
    rain_sensitivity: SensitivityLevel | None
    heat_sensitivity: SensitivityLevel | None
    indoor_outdoor_preference: IndoorOutdoorPreference | None
    provenance: dict[str, FieldProvenance] = field(default_factory=dict)
    llm_preferences: NaturalLanguagePreferences | None = None


@dataclass(frozen=True, slots=True)
class LLMExtractionMetadata:
    provider: str
    model: str
    prompt_version: str
    latency_ms: int
    success: bool
    validation_success: bool
    retry_count: int
    llm_available: bool
    failure_type: str | None = None
    is_demo: bool = False


@dataclass(frozen=True, slots=True)
class LLMRawExtraction:
    """Provider return value before schema validation."""

    payload: dict[str, object]
    provider: str
    model: str
    latency_ms: int
    is_demo: bool = False
