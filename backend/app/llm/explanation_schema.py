"""Strict structured output schema for itinerary explanations (Phase 10)."""

from __future__ import annotations

from pydantic import BaseModel, ConfigDict, Field

from app.domain.explanation import (
    DayExplanation,
    ExclusionExplanation,
    ItineraryExplanation,
    PlaceExplanation,
)


class DayExplanationModel(BaseModel):
    model_config = ConfigDict(extra="forbid")

    day: int = Field(..., ge=1, le=60)
    date: str | None = None
    summary: str = Field(..., min_length=1, max_length=800)
    highlights: list[str] = Field(default_factory=list, max_length=8)


class PlaceExplanationModel(BaseModel):
    model_config = ConfigDict(extra="forbid")

    place_id: str = Field(..., min_length=1, max_length=200)
    place_name: str = Field(..., min_length=1, max_length=200)
    reason: str = Field(..., min_length=1, max_length=800)
    bullets: list[str] = Field(default_factory=list, max_length=8)


class ExclusionExplanationModel(BaseModel):
    model_config = ConfigDict(extra="forbid")

    place_id: str = Field(..., min_length=1, max_length=200)
    place_name: str = Field(..., min_length=1, max_length=200)
    reason: str = Field(..., min_length=1, max_length=800)
    reason_code: str | None = None


class ItineraryExplanationModel(BaseModel):
    """LLM explanation output — forbid free-form extras."""

    model_config = ConfigDict(extra="forbid")

    overview: str = Field(..., min_length=1, max_length=2000)
    days: list[DayExplanationModel] = Field(default_factory=list, max_length=30)
    place_reasons: list[PlaceExplanationModel] = Field(
        default_factory=list, max_length=40
    )
    selection_explanations: list[PlaceExplanationModel] = Field(
        default_factory=list, max_length=40
    )
    exclusions: list[ExclusionExplanationModel] = Field(
        default_factory=list, max_length=40
    )
    tradeoffs: list[str] = Field(default_factory=list, max_length=12)
    weather_notes: list[str] = Field(default_factory=list, max_length=12)
    scheduling_notes: list[str] = Field(default_factory=list, max_length=12)
    algorithm_notes: list[str] = Field(default_factory=list, max_length=8)

    def to_domain(self) -> ItineraryExplanation:
        return ItineraryExplanation(
            overview=self.overview.strip(),
            days=tuple(
                DayExplanation(
                    day=d.day,
                    date=d.date,
                    summary=d.summary.strip(),
                    highlights=tuple(h.strip() for h in d.highlights if h.strip()),
                )
                for d in self.days
            ),
            place_reasons=tuple(
                PlaceExplanation(
                    place_id=p.place_id,
                    place_name=p.place_name,
                    reason=p.reason.strip(),
                    bullets=tuple(b.strip() for b in p.bullets if b.strip()),
                )
                for p in self.place_reasons
            ),
            selection_explanations=tuple(
                PlaceExplanation(
                    place_id=p.place_id,
                    place_name=p.place_name,
                    reason=p.reason.strip(),
                    bullets=tuple(b.strip() for b in p.bullets if b.strip()),
                )
                for p in self.selection_explanations
            ),
            exclusions=tuple(
                ExclusionExplanation(
                    place_id=e.place_id,
                    place_name=e.place_name,
                    reason=e.reason.strip(),
                    reason_code=e.reason_code,
                )
                for e in self.exclusions
            ),
            tradeoffs=tuple(t.strip() for t in self.tradeoffs if t.strip()),
            weather_notes=tuple(t.strip() for t in self.weather_notes if t.strip()),
            scheduling_notes=tuple(
                t.strip() for t in self.scheduling_notes if t.strip()
            ),
            algorithm_notes=tuple(t.strip() for t in self.algorithm_notes if t.strip()),
        )


EXPLANATION_JSON_SCHEMA: dict[str, object] = {
    "type": "object",
    "additionalProperties": False,
    "properties": {
        "overview": {"type": "string"},
        "days": {
            "type": "array",
            "items": {
                "type": "object",
                "additionalProperties": False,
                "properties": {
                    "day": {"type": "integer"},
                    "date": {"type": ["string", "null"]},
                    "summary": {"type": "string"},
                    "highlights": {"type": "array", "items": {"type": "string"}},
                },
                "required": ["day", "date", "summary", "highlights"],
            },
        },
        "place_reasons": {
            "type": "array",
            "items": {
                "type": "object",
                "additionalProperties": False,
                "properties": {
                    "place_id": {"type": "string"},
                    "place_name": {"type": "string"},
                    "reason": {"type": "string"},
                    "bullets": {"type": "array", "items": {"type": "string"}},
                },
                "required": ["place_id", "place_name", "reason", "bullets"],
            },
        },
        "selection_explanations": {
            "type": "array",
            "items": {
                "type": "object",
                "additionalProperties": False,
                "properties": {
                    "place_id": {"type": "string"},
                    "place_name": {"type": "string"},
                    "reason": {"type": "string"},
                    "bullets": {"type": "array", "items": {"type": "string"}},
                },
                "required": ["place_id", "place_name", "reason", "bullets"],
            },
        },
        "exclusions": {
            "type": "array",
            "items": {
                "type": "object",
                "additionalProperties": False,
                "properties": {
                    "place_id": {"type": "string"},
                    "place_name": {"type": "string"},
                    "reason": {"type": "string"},
                    "reason_code": {"type": ["string", "null"]},
                },
                "required": ["place_id", "place_name", "reason", "reason_code"],
            },
        },
        "tradeoffs": {"type": "array", "items": {"type": "string"}},
        "weather_notes": {"type": "array", "items": {"type": "string"}},
        "scheduling_notes": {"type": "array", "items": {"type": "string"}},
        "algorithm_notes": {"type": "array", "items": {"type": "string"}},
    },
    "required": [
        "overview",
        "days",
        "place_reasons",
        "selection_explanations",
        "exclusions",
        "tradeoffs",
        "weather_notes",
        "scheduling_notes",
        "algorithm_notes",
    ],
}
