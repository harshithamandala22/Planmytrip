from __future__ import annotations

from httpx import AsyncClient


async def test_plan_trip_selects_must_and_orders_route(client: AsyncClient) -> None:
    response = await client.post(
        "/api/v1/trips/plan",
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
                "demo:chennai:guindy-national-park",
            ],
            "destination": "demo:chennai:elliot-beach",
            "constraints": {
                "max_attractions": 5,
                "max_budget": 5000,
                "max_total_travel_time_minutes": 300,
            },
            "objective": "BALANCED",
            "interests": ["HISTORY", "CULTURE"],
            "tour_type": "OPEN",
            "discover_additional": False,
        },
    )
    assert response.status_code == 200
    body = response.json()
    assert body["feasible"] is True
    priorities = {p["place_name"]: p["priority"] for p in body["selected_places"]}
    assert "Marina Beach" in priorities
    assert priorities["Marina Beach"] == "MUST_VISIT"
    assert "Fort St. George" in priorities
    assert body["route"] is not None
    assert body["route"]["feasible"] is True
    route_names = body["route"]["route_names"]
    assert "Marina Beach" in route_names
    assert "Fort St. George" in route_names
    # Excluded optionals do not appear in route
    excluded_names = {e["place_name"] for e in body["excluded_places"]}
    for name in excluded_names:
        assert name not in route_names or name in {
            "Kapaleeshwarar Temple",
            "Elliot's Beach",
        }


async def test_must_visit_infeasible_returns_409(client: AsyncClient) -> None:
    response = await client.post(
        "/api/v1/trips/plan",
        json={
            "origin": "demo:chennai:marina-beach",
            "must_visit": [
                "demo:chennai:fort-st-george",
                "demo:chennai:kapaleeshwarar-temple",
                "demo:chennai:san-thome-basilica",
                "demo:chennai:government-museum",
                "demo:chennai:guindy-national-park",
            ],
            "nice_to_have": [],
            "discovered": [],
            "constraints": {"max_attractions": 3},
            "objective": "BALANCED",
            "interests": [],
        },
    )
    assert response.status_code == 409
    body = response.json()
    assert body["error"] == "infeasible_plan"
    assert "violations" in body["details"]
    assert body["details"]["relaxation_suggestions"]


async def test_phase5_optimize_still_works(client: AsyncClient) -> None:
    response = await client.post(
        "/api/v1/route/optimize",
        json={
            "origin": "demo:chennai:kapaleeshwarar-temple",
            "stops": [
                "demo:chennai:marina-beach",
                "demo:chennai:fort-st-george",
            ],
            "destination": "demo:chennai:san-thome-basilica",
            "weight": "TRAVEL_TIME",
            "algorithm": "AUTO",
            "tour_type": "OPEN",
        },
    )
    assert response.status_code == 200
    assert response.json()["feasible"] is True
