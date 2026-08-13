"""Phase 10 itinerary explanation domain models.

Explanations describe deterministic planning results. They never alter the plan.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from enum import StrEnum
from typing import Any


class ExplanationType(StrEnum):
    TRIP_OVERVIEW = "TRIP_OVERVIEW"
    DAY_SUMMARY = "DAY_SUMMARY"
    PLACE_REASON = "PLACE_REASON"
    SELECTION_REASON = "SELECTION_REASON"
    EXCLUSION_REASON = "EXCLUSION_REASON"
    SCHEDULING_REASON = "SCHEDULING_REASON"
    WEATHER_REASON = "WEATHER_REASON"
    TRADEOFF = "TRADEOFF"
    ALGORITHM = "ALGORITHM"


@dataclass(frozen=True, slots=True)
class ExplanationMetadata:
    provider: str
    model: str
    prompt_version: str
    latency_ms: int
    success: bool
    validation_success: bool
    grounding_success: bool
    retry_count: int
    llm_available: bool
    used_fallback: bool
    failure_type: str | None = None
    is_demo: bool = False
    explanation_types: tuple[str, ...] = ()


@dataclass(frozen=True, slots=True)
class ItineraryExplanationContext:
    """Clean serializable facts for the LLM — no ORM / provider objects."""

    payload: dict[str, Any]
    selected_place_ids: frozenset[str]
    excluded_place_ids: frozenset[str]
    must_visit_ids: frozenset[str]
    place_names_by_id: dict[str, str]
    scheduled_arrivals: dict[str, str]  # place_id → ISO arrival
    route_order: tuple[str, ...]
    algorithm: str | None
    optimal: bool | None
    weather_available: bool
    feasible: bool
    objective: str | None

    def to_llm_json(self) -> dict[str, Any]:
        return dict(self.payload)


@dataclass(frozen=True, slots=True)
class DayExplanation:
    day: int
    date: str | None
    summary: str
    highlights: tuple[str, ...] = ()


@dataclass(frozen=True, slots=True)
class PlaceExplanation:
    place_id: str
    place_name: str
    reason: str
    bullets: tuple[str, ...] = ()


@dataclass(frozen=True, slots=True)
class ExclusionExplanation:
    place_id: str
    place_name: str
    reason: str
    reason_code: str | None = None


@dataclass(frozen=True, slots=True)
class ItineraryExplanation:
    overview: str
    days: tuple[DayExplanation, ...] = ()
    place_reasons: tuple[PlaceExplanation, ...] = ()
    selection_explanations: tuple[PlaceExplanation, ...] = ()
    exclusions: tuple[ExclusionExplanation, ...] = ()
    tradeoffs: tuple[str, ...] = ()
    weather_notes: tuple[str, ...] = ()
    scheduling_notes: tuple[str, ...] = ()
    algorithm_notes: tuple[str, ...] = ()
    metadata: ExplanationMetadata = field(
        default_factory=lambda: ExplanationMetadata(
            provider="none",
            model="none",
            prompt_version="v1",
            latency_ms=0,
            success=False,
            validation_success=False,
            grounding_success=False,
            retry_count=0,
            llm_available=False,
            used_fallback=True,
        )
    )
