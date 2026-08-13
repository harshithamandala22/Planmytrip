"""E2E: interest-based discovery → plan → schedule (no hardcoded itinerary)."""

from __future__ import annotations

from httpx import AsyncClient

from app.providers.places.demo_data import DEMO_PLACES


async def test_chennai_discover_relaxed_history_beaches_food(
    client: AsyncClient,
) -> None:
    """User gives destination + interests + NL preferences, not a place list."""
    prefs = await client.post(
        "/api/v1/constraints/parse",
        json={
            "text": (
                "I want a relaxed trip and I don't want too much walking. "
                "Avoid outdoor places between 12 PM and 4 PM."
            )
        },
    )
    assert prefs.status_code == 200
    pref_body = prefs.json()
    assert pref_body.get("preferences") is not None or pref_body.get("success") is not False

    location = await client.post(
        "/api/v1/locations/resolve",
        json={"query": "Chennai"},
    )
    assert location.status_code == 200
    assert location.json()["name"] == "Chennai"

    schedule = await client.post(
        "/api/v1/trips/weather-aware-schedule",
        json={
            "origin": "demo:chennai:chennai-central",
            "must_visit": [],
            "nice_to_have": [],
            "discovered": [],
            "discover_additional": True,
            "constraints": {
                "max_budget": 8000,
                "max_attractions": 8,
                "min_attractions": 2,
            },
            "objective": "RELAXED",
            "interests": ["HISTORY", "BEACH", "FOOD"],
            "natural_language_preferences": (
                "I want a relaxed trip and I don't want too much walking. "
                "Avoid outdoor places between 12 PM and 4 PM."
            ),
            "avoided_hours": ["12:00-16:00"],
            "start_date": "2026-08-15",
            "end_date": "2026-08-16",
            "day_start": "09:00",
            "day_end": "20:00",
            "max_attractions_per_day": 4,
            "max_daily_travel_time_minutes": 240,
            "include_explanation": True,
        },
    )
    assert schedule.status_code == 200, schedule.text
    body = schedule.json()
    assert body["feasible"] is True
    days = body["schedule"]["days"]
    assert 1 <= len(days) <= 2

    by_name = {p.name: p for p in DEMO_PLACES}
    selected_names: list[str] = []
    selected_categories: set[str] = set()
    for day in days:
        assert day.get("timeline") is not None
        for stop in day["stops"]:
            selected_names.append(stop["place_name"])
            place = by_name[stop["place_name"]]
            selected_categories.update(place.categories)
            assert stop.get("arrival")
            assert stop.get("departure")

    assert len(selected_names) >= 1
    # Interests HISTORY / BEACH / FOOD should influence the selected set
    assert selected_categories & {
        "history",
        "museum",
        "beach",
        "food",
        "cafe",
        "culture",
        "temple",
        "landmark",
    }

    assert body["map"]["markers"]
    assert "weather" in body
    assert body.get("explanation") is not None


async def test_must_visit_preserved_with_discovery(client: AsyncClient) -> None:
    schedule = await client.post(
        "/api/v1/trips/weather-aware-schedule",
        json={
            "origin": "demo:chennai:chennai-central",
            "must_visit": [
                "demo:chennai:marina-beach",
                "demo:chennai:fort-st-george",
            ],
            "nice_to_have": ["demo:chennai:government-museum"],
            "discovered": [],
            "discover_additional": True,
            "constraints": {"max_attractions": 8, "max_budget": 10000},
            "objective": "BALANCED",
            "interests": ["HISTORY", "BEACH"],
            "start_date": "2026-08-15",
            "end_date": "2026-08-16",
            "day_start": "09:00",
            "day_end": "20:00",
            "max_attractions_per_day": 4,
            "include_explanation": False,
        },
    )
    assert schedule.status_code == 200, schedule.text
    body = schedule.json()
    assert body["feasible"] is True
    scheduled = {
        stop["place_name"]
        for day in body["schedule"]["days"]
        for stop in day["stops"]
    }
    assert "Marina Beach" in scheduled
    assert "Fort St. George" in scheduled
