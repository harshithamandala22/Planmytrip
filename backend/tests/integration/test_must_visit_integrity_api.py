"""Phase 13 regression: MUST_VISIT is never silently dropped."""

from __future__ import annotations

from httpx import AsyncClient


async def test_infeasible_must_visit_returns_409(client: AsyncClient) -> None:
    # Extremely tight attraction cap with many must-visit places.
    payload = {
        "origin": "demo:chennai:kapaleeshwarar-temple",
        "must_visit": [
            "demo:chennai:marina-beach",
            "demo:chennai:fort-st-george",
            "demo:chennai:san-thome-basilica",
            "demo:chennai:government-museum",
            "demo:chennai:guindy-national-park",
        ],
        "nice_to_have": [],
        "discovered": [],
        "constraints": {
            "max_budget": 50000,
            "max_attractions": 2,
            "min_attractions": 1,
        },
        "objective": "BALANCED",
        "interests": ["HISTORY"],
    }
    response = await client.post("/api/v1/trips/plan", json=payload)
    assert response.status_code == 409
    body = response.json()
    assert body["error"] == "infeasible_plan"
    details = body.get("details") or {}
    # Structured infeasibility — never a silent drop of MUST places.
    assert details or "must" in body["message"].lower() or "attraction" in body[
        "message"
    ].lower()


async def test_feasible_plan_keeps_all_must_visits(client: AsyncClient) -> None:
    payload = {
        "origin": "demo:chennai:kapaleeshwarar-temple",
        "must_visit": [
            "demo:chennai:marina-beach",
            "demo:chennai:fort-st-george",
        ],
        "nice_to_have": ["demo:chennai:san-thome-basilica"],
        "discovered": [],
        "constraints": {
            "max_budget": 50000,
            "max_attractions": 6,
            "min_attractions": 2,
        },
        "objective": "BALANCED",
        "interests": ["HISTORY", "BEACH"],
    }
    response = await client.post("/api/v1/trips/plan", json=payload)
    assert response.status_code == 200
    body = response.json()
    assert body["feasible"] is True
    selected_names = {p["place_name"] for p in body["selected_places"]}
    assert "Marina Beach" in selected_names
    assert "Fort St. George" in selected_names
    must = [p for p in body["selected_places"] if p["priority"] == "MUST_VISIT"]
    assert len(must) >= 2
