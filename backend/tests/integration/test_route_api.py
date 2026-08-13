from __future__ import annotations

from httpx import AsyncClient

from app.providers.places.demo_data import DEMO_PLACES


async def test_shortest_path_by_provider_ids(client: AsyncClient) -> None:
    response = await client.post(
        "/api/v1/route/shortest-path",
        json={
            "origin": "demo:chennai:kapaleeshwarar-temple",
            "destination": "demo:chennai:marina-beach",
            "weight": "TRAVEL_TIME",
            "place_ids": [
                "demo:chennai:kapaleeshwarar-temple",
                "demo:chennai:san-thome-basilica",
                "demo:chennai:marina-beach",
                "demo:chennai:fort-st-george",
            ],
        },
    )
    assert response.status_code == 200
    body = response.json()
    assert body["algorithm"] == "DIJKSTRA"
    assert body["found"] is True
    assert body["path_names"][0] == "Kapaleeshwarar Temple"
    assert body["path_names"][-1] == "Marina Beach"
    assert body["nodes_explored"] >= 1
    assert body["execution_time_ms"] >= 0
    assert body["total_distance_km"] > 0
    assert body["total_travel_time_minutes"] > 0


async def test_shortest_path_same_start_end(client: AsyncClient) -> None:
    place_id = DEMO_PLACES[0].provider_place_id
    response = await client.post(
        "/api/v1/route/shortest-path",
        json={
            "origin": place_id,
            "destination": place_id,
            "weight": "DISTANCE",
            "place_ids": [place_id, DEMO_PLACES[1].provider_place_id],
        },
    )
    assert response.status_code == 200
    body = response.json()
    assert body["found"] is True
    assert body["total_weight"] == 0
    assert len(body["path"]) == 1


async def test_shortest_path_unknown_place(client: AsyncClient) -> None:
    response = await client.post(
        "/api/v1/route/shortest-path",
        json={
            "origin": "demo:chennai:marina-beach",
            "destination": "totally-unknown-place-xyz",
            "weight": "DISTANCE",
        },
    )
    assert response.status_code == 404


async def test_build_graph_metadata(client: AsyncClient) -> None:
    response = await client.post(
        "/api/v1/route/graph",
        json={
            "place_ids": [
                "demo:chennai:marina-beach",
                "demo:chennai:fort-st-george",
                "demo:chennai:kapaleeshwarar-temple",
            ]
        },
    )
    assert response.status_code == 200
    body = response.json()
    assert body["nodes"] == 3
    assert body["edges"] == 6
    assert body["directed"] is True


async def test_phase2_place_search_still_works(client: AsyncClient) -> None:
    response = await client.post(
        "/api/v1/places/search",
        json={
            "location": {"latitude": 13.0827, "longitude": 80.2707},
            "query": "beach",
            "radius": 15000,
            "limit": 5,
        },
    )
    assert response.status_code == 200
    assert response.json()["count"] > 0
