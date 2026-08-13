"""Explanation service: schema failure, grounding retry, fallback."""

from __future__ import annotations

import pytest

from app.config import Settings
from app.core.exceptions import ProviderUnavailableError
from app.domain.llm_preferences import LLMRawExtraction
from app.services.explanation_context_builder import build_explanation_context
from app.services.itinerary_explanation_service import ItineraryExplanationService


def _sample_weather_aware() -> dict:
    return {
        "feasible": True,
        "schedule": {
            "feasible": True,
            "plan": {
                "feasible": True,
                "objective": "RELAXED",
                "selected_places": [
                    {
                        "place_id": "p1",
                        "place_name": "Fort St. George",
                        "priority": "MUST_VISIT",
                        "score": 0.9,
                        "visit_duration_minutes": 90,
                    }
                ],
                "excluded_places": [
                    {
                        "place_id": "p2",
                        "place_name": "DakshinaChitra",
                        "priority": "NICE_TO_HAVE",
                        "reason_code": "MAX_TOTAL_TRAVEL_TIME",
                        "reason": "Exceeded travel capacity",
                        "score": 0.4,
                    }
                ],
                "route": {
                    "algorithm": "DP_BITMASK",
                    "optimal": True,
                    "route": ["p1"],
                    "route_names": ["Fort St. George"],
                    "total_travel_time_minutes": 0,
                    "total_distance_km": 0,
                    "selection_reason": "N=1 <= TSP_BITMASK_MAX_N=12",
                },
                "optimization_metadata": {
                    "algorithm": "DP_BITMASK",
                    "optimal": True,
                    "selection_reason": "N=1 <= TSP_BITMASK_MAX_N=12",
                },
                "selection_metadata": {"method": "greedy"},
                "constraints": {},
            },
            "days": [
                {
                    "day": 1,
                    "date": "2026-08-15",
                    "travel_time_minutes": 0,
                    "distance_km": 0,
                    "stops": [
                        {
                            "place_id": "p1",
                            "place_name": "Fort St. George",
                            "priority": "MUST_VISIT",
                            "arrival": "2026-08-15T10:00",
                            "departure": "2026-08-15T11:30",
                            "scheduling_reason": "Scheduled within opening hours.",
                            "opening_hours_status": "OPEN",
                        }
                    ],
                }
            ],
            "summary": {
                "number_of_days": 1,
                "scheduled_attractions": 1,
                "unscheduled_attractions": 0,
            },
            "unscheduled": [],
            "scheduling_metadata": {
                "scheduler_algorithm": "GREEDY_DAY_PACK_EARLIEST_FEASIBLE"
            },
        },
        "weather": {
            "available": True,
            "provider": "demo",
            "is_demo": True,
            "reason": None,
        },
        "weather_days": [
            {
                "date": "2026-08-15",
                "outdoor_suitability": "GOOD",
                "day_score": 80,
                "stops": [
                    {
                        "place_id": "p1",
                        "place_name": "Fort St. George",
                        "visit_score": 0.8,
                        "weather_suitability": 0.85,
                        "reasons": ["Indoor-friendly slot."],
                        "rescheduled": False,
                    }
                ],
            }
        ],
        "best_times": [],
        "reschedule_count": 0,
    }


class _GoodLLM:
    name = "mock"
    model = "mock-1"
    is_demo = False
    is_available = True

    async def extract_preferences(self, **kwargs: object) -> LLMRawExtraction:
        raise NotImplementedError

    async def generate_explanation(self, **kwargs: object) -> LLMRawExtraction:
        return LLMRawExtraction(
            payload={
                "overview": "Your trip focuses on Fort St. George as a must-visit stop.",
                "days": [
                    {
                        "day": 1,
                        "date": "2026-08-15",
                        "summary": "Day 1 visits Fort St. George.",
                        "highlights": ["Heritage focus"],
                    }
                ],
                "place_reasons": [
                    {
                        "place_id": "p1",
                        "place_name": "Fort St. George",
                        "reason": "Scheduled within opening hours.",
                        "bullets": ["Indoor-friendly slot."],
                    }
                ],
                "selection_explanations": [
                    {
                        "place_id": "p1",
                        "place_name": "Fort St. George",
                        "reason": "Included as MUST VISIT.",
                        "bullets": [],
                    }
                ],
                "exclusions": [
                    {
                        "place_id": "p2",
                        "place_name": "DakshinaChitra",
                        "reason": "Exceeded travel capacity",
                        "reason_code": "MAX_TOTAL_TRAVEL_TIME",
                    }
                ],
                "tradeoffs": ["Travel capacity limited optional stops."],
                "weather_notes": ["Forecast data was available for scoring."],
                "scheduling_notes": ["Earliest-feasible day packing used."],
                "algorithm_notes": [
                    "Route ordering used DP_BITMASK with an exact result."
                ],
            },
            provider=self.name,
            model=self.model,
            latency_ms=5,
        )


class _BadGroundingLLM(_GoodLLM):
    async def generate_explanation(self, **kwargs: object) -> LLMRawExtraction:
        payload = (await super().generate_explanation(**kwargs)).payload
        payload = dict(payload)
        payload["overview"] = "Fort St. George was excluded from the trip."
        payload["exclusions"] = [
            {
                "place_id": "p1",
                "place_name": "Fort St. George",
                "reason": "Dropped",
                "reason_code": None,
            }
        ]
        return LLMRawExtraction(
            payload=payload,
            provider=self.name,
            model=self.model,
            latency_ms=5,
        )


class _UnavailableLLM:
    name = "openai"
    model = "gpt"
    is_demo = False
    is_available = False

    async def extract_preferences(self, **kwargs: object) -> LLMRawExtraction:
        raise ProviderUnavailableError("no key", details={"failure_type": "missing_api_key"})

    async def generate_explanation(self, **kwargs: object) -> LLMRawExtraction:
        raise ProviderUnavailableError("no key", details={"failure_type": "missing_api_key"})


@pytest.mark.asyncio
async def test_valid_explanation() -> None:
    service = ItineraryExplanationService(
        llm=_GoodLLM(),
        settings=Settings(_env_file=None, llm_enabled=True, llm_max_retries=1),
    )
    result = await service.explain_from_payloads(weather_aware=_sample_weather_aware())
    assert result.metadata.success is True
    assert result.metadata.used_fallback is False
    assert "Fort St. George" in result.overview


@pytest.mark.asyncio
async def test_grounding_failure_falls_back() -> None:
    service = ItineraryExplanationService(
        llm=_BadGroundingLLM(),
        settings=Settings(_env_file=None, llm_enabled=True, llm_max_retries=0),
    )
    result = await service.explain_from_payloads(weather_aware=_sample_weather_aware())
    assert result.metadata.used_fallback is True
    assert result.metadata.failure_type == "grounding_validation"
    # Fallback still mentions real selected place
    assert any("Fort" in p.place_name for p in result.place_reasons)


@pytest.mark.asyncio
async def test_unavailable_falls_back() -> None:
    service = ItineraryExplanationService(
        llm=_UnavailableLLM(),
        settings=Settings(_env_file=None, llm_enabled=True),
    )
    result = await service.explain_from_payloads(weather_aware=_sample_weather_aware())
    assert result.metadata.used_fallback is True
    assert result.metadata.llm_available is False


def test_context_builder_extracts_ids() -> None:
    ctx = build_explanation_context(weather_aware=_sample_weather_aware())
    assert "p1" in ctx.selected_place_ids
    assert "p2" in ctx.excluded_place_ids
    assert ctx.algorithm == "DP_BITMASK"
    assert ctx.weather_available is True
