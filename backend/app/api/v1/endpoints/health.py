"""Health check endpoints.

- ``/api/v1/health`` — detailed status (always 200; ``status`` may be degraded)
- ``/health/ready`` — readiness probe (503 when database is unavailable)

Health checks never call expensive external provider APIs.
"""

from __future__ import annotations

from typing import Literal

from fastapi import APIRouter, Response, status
from pydantic import BaseModel

from app.config import get_settings
from app.core.cache import check_redis_connection
from app.db.session import check_database_connection

router = APIRouter()


class DependencyStatus(BaseModel):
    database: Literal["ok", "unavailable"]
    cache: Literal["ok", "unavailable"]


class HealthResponse(BaseModel):
    status: Literal["ok", "degraded"]
    app_name: str
    environment: str
    demo_mode: bool
    dependencies: DependencyStatus


@router.get("/health", response_model=HealthResponse, tags=["system"])
async def health_check() -> HealthResponse:
    settings = get_settings()

    db_ok = await check_database_connection()
    cache_ok = await check_redis_connection()

    overall_status: Literal["ok", "degraded"] = "ok" if (db_ok and cache_ok) else "degraded"

    return HealthResponse(
        status=overall_status,
        app_name=settings.app_name,
        environment=settings.environment,
        demo_mode=settings.demo_mode,
        dependencies=DependencyStatus(
            database="ok" if db_ok else "unavailable",
            cache="ok" if cache_ok else "unavailable",
        ),
    )


@router.get("/health/ready", tags=["system"])
async def readiness(response: Response) -> dict[str, object]:
    """Readiness: fail when the database is unreachable.

    Redis failure alone does not mark the app unready — cache falls back to
    in-process TTL storage.
    """
    db_ok = await check_database_connection()
    cache_ok = await check_redis_connection()
    if not db_ok:
        response.status_code = status.HTTP_503_SERVICE_UNAVAILABLE
        return {
            "status": "not_ready",
            "dependencies": {
                "database": "unavailable",
                "cache": "ok" if cache_ok else "unavailable",
            },
        }
    return {
        "status": "ready",
        "dependencies": {
            "database": "ok",
            "cache": "ok" if cache_ok else "unavailable",
        },
    }
