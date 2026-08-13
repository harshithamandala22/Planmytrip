from __future__ import annotations

from httpx import AsyncClient


async def test_schedule_trip_multi_day(client: AsyncClient) -> None:
    response = await client.post(
        "/api/v1/trips/schedule",
        json={
            "origin": "demo:chennai:kapaleeshwarar-temple",
            "must_visit": [
                "demo:chennai:marina-beach",
                "demo:chennai:fort-st-george",
            ],
            "nice_to_have": [
                "demo:chennai:san-thome-basilica",
                "demo:chennai:dakshinachitra",
            ],
            "discovered": [
                "demo:chennai:government-museum",
            ],
            "destination": "demo:chennai:elliot-beach",
            "constraints": {
                "max_attractions": 6,
                "max_budget": 8000,
            },
            "objective": "BALANCED",
            "interests": ["HISTORY", "CULTURE"],
            "start_date": "2026-08-15",
            "end_date": "2026-08-16",
            "day_start": "09:00",
            "day_end": "20:00",
            "meal_duration_minutes": {
                "breakfast": 30,
                "lunch": 60,
                "dinner": 60,
            },
            "break_duration_minutes": 20,
            "max_attractions_per_day": 4,
        },
    )
    assert response.status_code == 200, response.text
    body = response.json()
    assert body["feasible"] is True
    assert body["summary"]["number_of_days"] == 2
    assert body["plan"]["feasible"] is True

    scheduled_names = [
        stop["place_name"] for day in body["days"] for stop in day["stops"]
    ]
    assert "Marina Beach" in scheduled_names
    assert "Fort St. George" in scheduled_names

    # Invariants
    seen: set[str] = set()
    for day in body["days"]:
        for stop in day["stops"]:
            assert stop["arrival"] < stop["departure"]
            assert stop["place_id"] not in seen
            seen.add(stop["place_id"])
        timeline = day["timeline"]
        for left, right in zip(timeline, timeline[1:], strict=False):
            assert left["end"] <= right["start"] or left["end"] == right["start"]


async def test_schedule_must_closed_weekend_returns_409(client: AsyncClient) -> None:
    response = await client.post(
        "/api/v1/trips/schedule",
        json={
            "origin": "demo:chennai:marina-beach",
            "must_visit": ["demo:chennai:rippon-building"],
            "nice_to_have": [],
            "discovered": [],
            "start_date": "2026-08-15",
            "end_date": "2026-08-16",
            "day_start": "09:00",
            "day_end": "20:00",
            "objective": "BALANCED",
        },
    )
    assert response.status_code == 409
    body = response.json()
    assert body["error"] == "infeasible_plan"
    assert body["details"]["stage"] == "scheduling"


async def test_cross_phase_plan_then_schedule_consistency(client: AsyncClient) -> None:
    plan = await client.post(
        "/api/v1/trips/plan",
        json={
            "origin": "demo:chennai:kapaleeshwarar-temple",
            "must_visit": [
                "demo:chennai:marina-beach",
                "demo:chennai:san-thome-basilica",
            ],
            "nice_to_have": ["demo:chennai:government-museum"],
            "discovered": [],
            "constraints": {"max_attractions": 5},
            "objective": "BALANCED",
            "interests": ["HISTORY"],
        },
    )
    assert plan.status_code == 200
    plan_body = plan.json()
    must_names = {
        p["place_name"]
        for p in plan_body["selected_places"]
        if p["priority"] == "MUST_VISIT"
    }

    schedule = await client.post(
        "/api/v1/trips/schedule",
        json={
            "origin": "demo:chennai:kapaleeshwarar-temple",
            "must_visit": [
                "demo:chennai:marina-beach",
                "demo:chennai:san-thome-basilica",
            ],
            "nice_to_have": ["demo:chennai:government-museum"],
            "discovered": [],
            "constraints": {"max_attractions": 5},
            "objective": "BALANCED",
            "interests": ["HISTORY"],
            "start_date": "2026-08-15",
            "end_date": "2026-08-15",
            "day_start": "09:00",
            "day_end": "20:00",
        },
    )
    assert schedule.status_code == 200, schedule.text
    schedule_body = schedule.json()
    scheduled = {
        stop["place_name"]
        for day in schedule_body["days"]
        for stop in day["stops"]
    }
    assert must_names <= scheduled
