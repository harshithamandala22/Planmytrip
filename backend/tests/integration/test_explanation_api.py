"""POST /api/v1/trips/explanation + optional attach on weather-aware schedule."""

from __future__ import annotations

import pytest
from httpx import AsyncClient

from app.config import get_settings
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
async def test_explanation_endpoint_demo(
    client: AsyncClient, _demo_settings: None
) -> None:
    search = await client.post(
        "/api/v1/places/search",
        json={
            "location": {"latitude": 13.08, "longitude": 80.27},
            "query": "historical",
            "limit": 3,
        },
    )
    places = search.json()["places"]
    origin = places[0]["provider_place_id"]
    must = [p["provider_place_id"] for p in places[:2]]

    schedule = await client.post(
        "/api/v1/trips/weather-aware-schedule",
        json={
            "origin": origin,
            "must_visit": must,
            "nice_to_have": [],
            "discovered": [],
            "constraints": {"max_attractions": 6},
            "discover_additional": False,
            "start_date": "2026-08-15",
            "end_date": "2026-08-16",
            "include_explanation": False,
        },
    )
    assert schedule.status_code == 200
    wa = schedule.json()
    assert wa.get("explanation") in (None, {})

    # Explanation must not change itinerary — compare stop ids before/after
    before_stops = [
        s["place_id"] for d in wa["schedule"]["days"] for s in d["stops"]
    ]

    expl = await client.post(
        "/api/v1/trips/explanation",
        json={"weather_aware": wa},
    )
    assert expl.status_code == 200
    body = expl.json()
    assert body["overview"]
    assert body["metadata"]["prompt_version"] == "v1"
    assert "place_reasons" in body
    assert body["algorithm_notes"]

    after = await client.post(
        "/api/v1/trips/weather-aware-schedule",
        json={
            "origin": origin,
            "must_visit": must,
            "nice_to_have": [],
            "discovered": [],
            "constraints": {"max_attractions": 6},
            "discover_additional": False,
            "start_date": "2026-08-15",
            "end_date": "2026-08-16",
            "include_explanation": True,
        },
    )
    assert after.status_code == 200
    after_body = after.json()
    after_stops = [
        s["place_id"] for d in after_body["schedule"]["days"] for s in d["stops"]
    ]
    assert after_stops == before_stops
    assert after_body.get("explanation") is not None
    assert after_body["explanation"]["overview"]


@pytest.mark.asyncio
async def test_cross_phase_explanation_describes_actual_result(
    client: AsyncClient, _demo_settings: None
) -> None:
    search = await client.post(
        "/api/v1/places/search",
        json={
            "location": {"latitude": 13.08, "longitude": 80.27},
            "query": "beach",
            "limit": 3,
        },
    )
    places = search.json()["places"]
    origin = places[0]["provider_place_id"]
    must = [p["provider_place_id"] for p in places[:2]]
    names = {p["provider_place_id"]: p["name"] for p in places}

    response = await client.post(
        "/api/v1/trips/weather-aware-schedule",
        json={
            "origin": origin,
            "must_visit": must,
            "nice_to_have": [],
            "discovered": [],
            "constraints": {"max_attractions": 5},
            "discover_additional": False,
            "start_date": "2026-08-15",
            "end_date": "2026-08-16",
            "include_explanation": True,
            "natural_language_preferences": "I love beaches and history. Relaxed pace.",
        },
    )
    assert response.status_code == 200
    body = response.json()
    explanation = body["explanation"]
    assert explanation is not None
    # Selected place names from plan should appear in narration somewhere
    selected_names = [p["place_name"] for p in body["schedule"]["plan"]["selected_places"]]
    blob = explanation["overview"] + " ".join(
        p["place_name"] for p in explanation.get("place_reasons", [])
    )
    assert any(n in blob for n in selected_names)
    # Route algorithm from deterministic engine
    algo = body["schedule"]["plan"]["route"]["algorithm"]
    assert algo in explanation["algorithm_notes"][0] or algo.replace("_", " ") in (
        explanation["algorithm_notes"][0]
    )
    del names  # silence lint if unused in some runs
