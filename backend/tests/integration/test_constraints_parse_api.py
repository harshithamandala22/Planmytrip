"""POST /api/v1/constraints/parse + NL plan merge (Phase 9)."""

from __future__ import annotations

import pytest
from httpx import AsyncClient

from app.config import Settings, get_settings
from app.providers.llm.factory import reset_llm_provider_cache


@pytest.fixture
def _demo_settings(monkeypatch: pytest.MonkeyPatch) -> None:
    get_settings.cache_clear()
    reset_llm_provider_cache()
    monkeypatch.setenv("DEMO_MODE", "true")
    monkeypatch.setenv("LLM_ENABLED", "true")
    get_settings.cache_clear()
    reset_llm_provider_cache()
    yield
    get_settings.cache_clear()
    reset_llm_provider_cache()


@pytest.mark.asyncio
async def test_parse_constraints_demo(
    client: AsyncClient, _demo_settings: None
) -> None:
    response = await client.post(
        "/api/v1/constraints/parse",
        json={
            "text": (
                "I am travelling with my parents. I don't want too much walking "
                "and avoid outdoor activities from 12 to 4. I love history and beaches."
            )
        },
    )
    assert response.status_code == 200
    body = response.json()
    assert body["llm_available"] is True
    assert body["confidence"] is None
    assert "HISTORY" in body["preferences"]["interests"]
    assert "BEACH" in body["preferences"]["interests"]
    assert body["preferences"]["walking_tolerance"] == "LOW"
    avoid = body["preferences"]["avoid_outdoor"]
    assert avoid[0]["start"] == "12:00"
    assert avoid[0]["end"] == "16:00"
    assert body["metadata"]["is_demo"] is True
    assert "prompt_version" in body["metadata"]


@pytest.mark.asyncio
async def test_parse_unavailable_without_credentials(
    client: AsyncClient, monkeypatch: pytest.MonkeyPatch
) -> None:
    get_settings.cache_clear()
    reset_llm_provider_cache()
    monkeypatch.setenv("DEMO_MODE", "false")
    monkeypatch.setenv("LLM_ENABLED", "true")
    monkeypatch.setenv("LLM_PROVIDER", "openai")
    monkeypatch.delenv("LLM_API_KEY", raising=False)
    monkeypatch.delenv("OPENAI_API_KEY", raising=False)
    get_settings.cache_clear()
    reset_llm_provider_cache()

    response = await client.post(
        "/api/v1/constraints/parse",
        json={"text": "I love beaches"},
    )
    assert response.status_code == 200
    body = response.json()
    assert body["llm_available"] is False
    assert body["preferences"] is None
    assert "manually" in (body["message"] or "").lower()

    get_settings.cache_clear()
    reset_llm_provider_cache()


@pytest.mark.asyncio
async def test_plan_with_nl_and_explicit_override(
    client: AsyncClient, _demo_settings: None
) -> None:
    """LLM may infer travel=90; explicit constraint 120 must win."""
    # Resolve demo places first
    search = await client.post(
        "/api/v1/places/search",
        json={
            "location": {"latitude": 13.08, "longitude": 80.27},
            "query": "historical",
            "limit": 5,
        },
    )
    assert search.status_code == 200
    places = search.json()["places"]
    assert len(places) >= 2
    origin = places[0]["provider_place_id"]
    must = [p["provider_place_id"] for p in places[:2]]

    response = await client.post(
        "/api/v1/trips/plan",
        json={
            "origin": origin,
            "must_visit": must,
            "nice_to_have": [],
            "discovered": [],
            "natural_language_preferences": "Keep travel below 90 minutes.",
            "constraints": {"max_daily_travel_time_minutes": 120, "max_attractions": 6},
            "discover_additional": False,
        },
    )
    assert response.status_code == 200
    body = response.json()
    sources = body["preference_metadata"]["preference_sources"]
    assert sources["max_daily_travel_time_minutes"]["value"] == 120
    assert sources["max_daily_travel_time_minutes"]["source"] == "EXPLICIT"
    # Route still produced by deterministic engine when feasible
    assert "selected_places" in body


@pytest.mark.asyncio
async def test_cross_phase_nl_does_not_replace_optimizer(
    client: AsyncClient, _demo_settings: None
) -> None:
    search = await client.post(
        "/api/v1/places/search",
        json={
            "location": {"latitude": 13.08, "longitude": 80.27},
            "query": "beach",
            "limit": 4,
        },
    )
    places = search.json()["places"]
    origin = places[0]["provider_place_id"]
    must = [p["provider_place_id"] for p in places[:2]]

    response = await client.post(
        "/api/v1/trips/weather-aware-schedule",
        json={
            "origin": origin,
            "must_visit": must,
            "nice_to_have": [],
            "discovered": [],
            "natural_language_preferences": (
                "I want a relaxed trip with my parents. I love history and beaches. "
                "Avoid outdoor activities from 12 to 4."
            ),
            "start_date": "2026-08-15",
            "end_date": "2026-08-16",
            "constraints": {"max_attractions": 6},
            "discover_additional": False,
        },
    )
    assert response.status_code == 200
    body = response.json()
    assert "schedule" in body
    assert "days" in body["schedule"]
    # LLM metadata present; itinerary from deterministic engines
    assert body["schedule"]["preference_metadata"]["llm_used"] is True
    assert body["schedule"]["preference_metadata"]["success"] is True
    # No fabricated attraction names from NL alone
    for day in body["schedule"]["days"]:
        for stop in day["stops"]:
            assert stop["place_id"]
            assert stop["place_name"]


def test_settings_resolve_openai_alias(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("OPENAI_API_KEY", "sk-from-openai")
    monkeypatch.setenv("LLM_API_KEY", "sk-from-llm")
    s = Settings(_env_file=None)
    assert s.resolved_openai_api_key == "sk-from-openai"
    monkeypatch.delenv("OPENAI_API_KEY", raising=False)
    monkeypatch.setenv("LLM_API_KEY", "sk-from-llm")
    s2 = Settings(_env_file=None)
    assert s2.resolved_openai_api_key == "sk-from-llm"
