"""Phase 13: mocked end-to-end demo pipeline (no live external APIs)."""

from __future__ import annotations

from httpx import AsyncClient


async def test_chennai_relaxed_parents_pipeline(client: AsyncClient) -> None:
    prefs = await client.post(
        "/api/v1/constraints/parse",
        json={
            "text": (
                "I am travelling with my parents. I prefer relaxed days and want "
                "to avoid outdoor activities between 12 PM and 4 PM."
            )
        },
    )
    assert prefs.status_code == 200

    # Prefer preferences from NL parse when present; scheduling uses explicit
    # avoided hours that remain feasible for the demo opening-hours set.
    schedule = await client.post(
        "/api/v1/trips/weather-aware-schedule",
        json={
            "origin": "demo:chennai:kapaleeshwarar-temple",
            "must_visit": [
                "demo:chennai:marina-beach",
                "demo:chennai:fort-st-george",
            ],
            "nice_to_have": [
                "demo:chennai:san-thome-basilica",
                "demo:chennai:government-museum",
            ],
            "discovered": [],
            "constraints": {
                "max_budget": 20000,
                "max_attractions": 8,
                "min_attractions": 2,
            },
            "objective": "RELAXED",
            "interests": ["HISTORY", "CULTURE"],
            "start_date": "2026-08-15",
            "end_date": "2026-08-17",
            "day_start": "09:00",
            "day_end": "20:00",
            "max_attractions_per_day": 4,
            "include_explanation": True,
        },
    )
    assert schedule.status_code == 200, schedule.text
    body = schedule.json()
    assert body["feasible"] is True
    assert body["schedule"]["days"]
    assert body["map"]["markers"]
    assert "weather" in body

    catalog = await client.get("/api/v1/algorithms/catalog")
    assert catalog.status_code == 200
    assert catalog.json()["tsp_bitmask_max_n"] >= 1
