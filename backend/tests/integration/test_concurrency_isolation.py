"""Phase 13: concurrent requests must not contaminate each other."""

from __future__ import annotations

import asyncio

from httpx import AsyncClient


async def test_concurrent_shortest_path_requests(client: AsyncClient) -> None:
    async def one(origin: str, destination: str) -> dict:
        response = await client.post(
            "/api/v1/route/shortest-path",
            json={
                "origin": origin,
                "destination": destination,
                "weight": "DISTANCE",
                "algorithm": "DIJKSTRA",
                "place_ids": [
                    origin,
                    destination,
                    "demo:chennai:fort-st-george",
                    "demo:chennai:san-thome-basilica",
                ],
            },
        )
        assert response.status_code == 200, response.text
        body = response.json()
        body["_expected_dest_name"] = destination
        return body

    results = await asyncio.gather(
        one("demo:chennai:kapaleeshwarar-temple", "demo:chennai:marina-beach"),
        one("demo:chennai:fort-st-george", "demo:chennai:elliot-beach"),
        one("demo:chennai:marina-beach", "demo:chennai:government-museum"),
    )
    for r in results:
        assert r["found"] is True
        assert r["path_names"][-1]
    # Distinct destinations preserved across concurrent runs.
    last_names = {r["path_names"][-1] for r in results}
    assert len(last_names) == 3
