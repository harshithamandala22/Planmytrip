from __future__ import annotations

from httpx import AsyncClient


async def test_compare_dijkstra_and_astar(client: AsyncClient) -> None:
    response = await client.post(
        "/api/v1/algorithms/compare",
        json={
            "origin": "demo:chennai:kapaleeshwarar-temple",
            "destination": "demo:chennai:marina-beach",
            "weight": "TRAVEL_TIME",
            "place_ids": [
                "demo:chennai:kapaleeshwarar-temple",
                "demo:chennai:san-thome-basilica",
                "demo:chennai:marina-beach",
                "demo:chennai:fort-st-george",
                "demo:chennai:government-museum",
            ],
        },
    )
    assert response.status_code == 200
    body = response.json()
    assert body["problem"]["weight"] == "TRAVEL_TIME"
    assert len(body["results"]) == 2
    algorithms = {item["algorithm"] for item in body["results"]}
    assert algorithms == {"DIJKSTRA", "ASTAR"}
    assert body["comparison"]["same_optimal_cost"] is True
    for item in body["results"]:
        assert item["found"] is True
        assert item["nodes_explored"] >= 1
        assert item["execution_time_ms"] >= 0
        assert len(item["path"]) >= 2
        assert "exploration_order" in item


async def test_shortest_path_accepts_astar(client: AsyncClient) -> None:
    response = await client.post(
        "/api/v1/route/shortest-path",
        json={
            "origin": "demo:chennai:kapaleeshwarar-temple",
            "destination": "demo:chennai:marina-beach",
            "weight": "DISTANCE",
            "algorithm": "ASTAR",
            "place_ids": [
                "demo:chennai:kapaleeshwarar-temple",
                "demo:chennai:marina-beach",
                "demo:chennai:fort-st-george",
            ],
        },
    )
    assert response.status_code == 200
    body = response.json()
    assert body["algorithm"] == "ASTAR"
    assert body["found"] is True
    assert isinstance(body["exploration_order"], list)


async def test_shortest_path_defaults_to_dijkstra(client: AsyncClient) -> None:
    response = await client.post(
        "/api/v1/route/shortest-path",
        json={
            "origin": "demo:chennai:kapaleeshwarar-temple",
            "destination": "demo:chennai:marina-beach",
            "weight": "TRAVEL_TIME",
        },
    )
    assert response.status_code == 200
    assert response.json()["algorithm"] == "DIJKSTRA"
