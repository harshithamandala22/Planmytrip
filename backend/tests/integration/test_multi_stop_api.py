from __future__ import annotations

from httpx import AsyncClient


async def test_optimize_auto_uses_dp_for_small_n(client: AsyncClient) -> None:
    response = await client.post(
        "/api/v1/route/optimize",
        json={
            "origin": "demo:chennai:kapaleeshwarar-temple",
            "stops": [
                "demo:chennai:san-thome-basilica",
                "demo:chennai:marina-beach",
                "demo:chennai:fort-st-george",
            ],
            "destination": "demo:chennai:government-museum",
            "weight": "TRAVEL_TIME",
            "algorithm": "AUTO",
            "tour_type": "OPEN",
        },
    )
    assert response.status_code == 200
    body = response.json()
    assert body["feasible"] is True
    assert body["algorithm"] == "DP_BITMASK"
    assert body["optimal"] is True
    assert "N=" in (body["selection_reason"] or "")
    assert len(body["route_names"]) >= 4
    assert body["route_names"][0] == "Kapaleeshwarar Temple"
    assert body["route_names"][-1] == "Government Museum"
    assert body["total_travel_time_minutes"] > 0


async def test_optimize_nearest_neighbor(client: AsyncClient) -> None:
    response = await client.post(
        "/api/v1/route/optimize",
        json={
            "origin": "demo:chennai:marina-beach",
            "stops": [
                "demo:chennai:fort-st-george",
                "demo:chennai:kapaleeshwarar-temple",
            ],
            "destination": "demo:chennai:san-thome-basilica",
            "weight": "DISTANCE",
            "algorithm": "NEAREST_NEIGHBOR",
            "tour_type": "OPEN",
        },
    )
    assert response.status_code == 200
    body = response.json()
    assert body["feasible"] is True
    assert body["algorithm"] == "NEAREST_NEIGHBOR"
    assert body["optimal"] is False


async def test_optimize_closed_tour(client: AsyncClient) -> None:
    response = await client.post(
        "/api/v1/route/optimize",
        json={
            "origin": "demo:chennai:marina-beach",
            "stops": [
                "demo:chennai:fort-st-george",
                "demo:chennai:kapaleeshwarar-temple",
            ],
            "weight": "COST",
            "algorithm": "DP_BITMASK",
            "tour_type": "CLOSED",
        },
    )
    assert response.status_code == 200
    body = response.json()
    assert body["feasible"] is True
    assert body["tour_type"] == "CLOSED"
    assert body["route_names"][0] == body["route_names"][-1]


async def test_compare_multi_stop(client: AsyncClient) -> None:
    response = await client.post(
        "/api/v1/algorithms/compare-multi-stop",
        json={
            "origin": "demo:chennai:kapaleeshwarar-temple",
            "stops": [
                "demo:chennai:san-thome-basilica",
                "demo:chennai:marina-beach",
                "demo:chennai:fort-st-george",
            ],
            "destination": "demo:chennai:government-museum",
            "weight": "DISTANCE",
            "tour_type": "OPEN",
        },
    )
    assert response.status_code == 200
    body = response.json()
    assert body["mode"] == "multi_stop"
    algorithms = {item["algorithm"] for item in body["results"]}
    assert "DP_BITMASK" in algorithms
    assert "NEAREST_NEIGHBOR" in algorithms
    assert "NEAREST_NEIGHBOR_2OPT" in algorithms
    assert body["dp_not_worse_than_heuristics"] is True
    for item in body["results"]:
        assert item["feasible"] is True
        assert item["execution_time_ms"] >= 0


async def test_phase4_shortest_path_compare_still_works(client: AsyncClient) -> None:
    response = await client.post(
        "/api/v1/algorithms/compare",
        json={
            "origin": "demo:chennai:kapaleeshwarar-temple",
            "destination": "demo:chennai:marina-beach",
            "weight": "TRAVEL_TIME",
            "place_ids": [
                "demo:chennai:kapaleeshwarar-temple",
                "demo:chennai:marina-beach",
                "demo:chennai:fort-st-george",
            ],
        },
    )
    assert response.status_code == 200
    assert response.json()["comparison"]["same_optimal_cost"] is True
