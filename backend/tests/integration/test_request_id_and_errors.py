"""Phase 13: request IDs and consistent error shapes."""

from __future__ import annotations

from httpx import AsyncClient


async def test_generates_request_id_header(client: AsyncClient) -> None:
    response = await client.get("/api/v1/health")
    assert response.status_code == 200
    assert "X-Request-ID" in response.headers
    assert len(response.headers["X-Request-ID"]) >= 8


async def test_accepts_incoming_request_id(client: AsyncClient) -> None:
    response = await client.get(
        "/api/v1/health", headers={"X-Request-ID": "phase13-test-id"}
    )
    assert response.headers["X-Request-ID"] == "phase13-test-id"


async def test_validation_error_shape(client: AsyncClient) -> None:
    response = await client.post("/api/v1/route/optimize", json={})
    assert response.status_code == 422
    body = response.json()
    assert body["error"] == "validation_error"
    assert "message" in body
    assert "details" in body


async def test_liveness_and_readiness(client: AsyncClient) -> None:
    live = await client.get("/health/live")
    assert live.status_code == 200
    ready = await client.get("/health/ready")
    assert ready.status_code in {200, 503}
    assert ready.json()["status"] in {"ready", "not_ready"}
