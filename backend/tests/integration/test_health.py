from __future__ import annotations

from httpx import AsyncClient


async def test_root_returns_app_metadata(client: AsyncClient) -> None:
    response = await client.get("/")
    assert response.status_code == 200
    body = response.json()
    assert body["status"] == "running"
    assert "api" in body


async def test_unversioned_health(client: AsyncClient) -> None:
    response = await client.get("/health")
    assert response.status_code == 200
    assert response.json() == {"status": "ok"}


async def test_versioned_health_reports_dependencies(client: AsyncClient) -> None:
    response = await client.get("/api/v1/health")
    assert response.status_code == 200
    body = response.json()

    assert body["status"] in {"ok", "degraded"}
    assert "demo_mode" in body
    assert set(body["dependencies"].keys()) == {"database", "cache"}
    assert body["dependencies"]["database"] in {"ok", "unavailable"}
    assert body["dependencies"]["cache"] in {"ok", "unavailable"}
