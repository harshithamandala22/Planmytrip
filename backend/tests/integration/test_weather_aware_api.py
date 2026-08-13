from __future__ import annotations

from httpx import AsyncClient


async def test_demo_weather_endpoint(client: AsyncClient) -> None:
    response = await client.get(
        "/api/v1/weather",
        params={
            "latitude": 13.0827,
            "longitude": 80.2707,
            "start_date": "2026-08-15",
            "end_date": "2026-08-15",
        },
    )
    assert response.status_code == 200, response.text
    body = response.json()
    assert body["available"] is True
    assert body["is_demo"] is True
    assert body["provider"] == "demo"
    assert body["hourly"]
    assert body["daily"]


async def test_weather_aware_schedule(client: AsyncClient) -> None:
    response = await client.post(
        "/api/v1/trips/weather-aware-schedule",
        json={
            "origin": "demo:chennai:kapaleeshwarar-temple",
            "must_visit": [
                "demo:chennai:marina-beach",
                "demo:chennai:fort-st-george",
            ],
            "nice_to_have": ["demo:chennai:san-thome-basilica"],
            "discovered": [],
            "start_date": "2026-08-15",
            "end_date": "2026-08-16",
            "day_start": "09:00",
            "day_end": "20:00",
            "objective": "BALANCED",
            "interests": ["HISTORY", "CULTURE"],
            "constraints": {"max_attractions": 6},
            "max_attractions_per_day": 4,
        },
    )
    assert response.status_code == 200, response.text
    body = response.json()
    assert body["feasible"] is True
    assert body["weather"]["available"] is True
    assert body["weather"]["is_demo"] is True
    assert body["schedule"]["days"]
    assert body["weather_days"]
    assert body["best_times"]

    must_names = {"Marina Beach", "Fort St. George"}
    scheduled = {
        stop["place_name"]
        for day in body["schedule"]["days"]
        for stop in day["stops"]
    }
    assert must_names <= scheduled

    # Opening-hours / day boundary invariants still hold
    for day in body["schedule"]["days"]:
        for stop in day["stops"]:
            assert stop["arrival"] < stop["departure"]


async def test_phase7_schedule_still_works(client: AsyncClient) -> None:
    response = await client.post(
        "/api/v1/trips/schedule",
        json={
            "origin": "demo:chennai:kapaleeshwarar-temple",
            "must_visit": ["demo:chennai:marina-beach"],
            "nice_to_have": [],
            "discovered": [],
            "start_date": "2026-08-15",
            "end_date": "2026-08-15",
            "day_start": "09:00",
            "day_end": "20:00",
            "objective": "BALANCED",
        },
    )
    assert response.status_code == 200
    assert response.json()["feasible"] is True
