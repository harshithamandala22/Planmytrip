"""FastAPI application entrypoint."""

from __future__ import annotations

from contextlib import asynccontextmanager

from fastapi import FastAPI, Request, status
from fastapi.exceptions import RequestValidationError
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import JSONResponse

from app.api.v1.router import api_router
from app.config import get_settings
from app.core.exceptions import AppError
from app.core.logging import configure_logging, get_logger
from app.core.middleware import RequestIdMiddleware

settings = get_settings()
configure_logging(settings.log_level)
logger = get_logger(__name__)


@asynccontextmanager
async def lifespan(_app: FastAPI):
    logger.info(
        "app_startup",
        environment=settings.environment,
        demo_mode=settings.demo_mode,
        tsp_bitmask_max_n=settings.tsp_bitmask_max_n,
        multi_stop_max_n=settings.multi_stop_max_n,
    )
    yield
    logger.info("app_shutdown")


app = FastAPI(
    title=settings.app_name,
    version="0.1.0",
    lifespan=lifespan,
    docs_url=None if settings.is_production else "/docs",
    redoc_url=None if settings.is_production else "/redoc",
    openapi_url=None if settings.is_production else "/openapi.json",
)

app.add_middleware(
    CORSMiddleware,
    allow_origins=settings.cors_allow_origins,
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)
app.add_middleware(RequestIdMiddleware)


def _error_body(
    *,
    error: str,
    message: str,
    details: dict | list | None = None,
) -> dict[str, object]:
    return {
        "error": error,
        "message": message,
        "details": details if details is not None else {},
    }


@app.exception_handler(AppError)
async def app_error_handler(_request: Request, exc: AppError) -> JSONResponse:
    """Translate domain/service errors into a safe, consistent JSON shape."""
    return JSONResponse(
        status_code=exc.status_code,
        content=_error_body(
            error=exc.error_code,
            message=exc.message,
            details=exc.details,
        ),
    )


@app.exception_handler(RequestValidationError)
async def validation_error_handler(
    _request: Request, exc: RequestValidationError
) -> JSONResponse:
    return JSONResponse(
        status_code=status.HTTP_422_UNPROCESSABLE_ENTITY,
        content=_error_body(
            error="validation_error",
            message="Request validation failed.",
            details={"errors": exc.errors()},
        ),
    )


@app.exception_handler(Exception)
async def unhandled_error_handler(request: Request, exc: Exception) -> JSONResponse:
    request_id = getattr(request.state, "request_id", None)
    logger.exception("unhandled_exception", request_id=request_id, error_type=type(exc).__name__)
    return JSONResponse(
        status_code=status.HTTP_500_INTERNAL_SERVER_ERROR,
        content=_error_body(
            error="internal_error",
            message="An unexpected error occurred.",
            details={"request_id": request_id} if request_id else {},
        ),
    )


@app.get("/", tags=["system"])
async def root() -> dict[str, str]:
    return {
        "name": settings.app_name,
        "status": "running",
        "docs": "/docs" if not settings.is_production else "",
        "api": settings.api_v1_prefix,
    }


app.include_router(api_router, prefix=settings.api_v1_prefix)


# Keep a bare, unversioned /health for container orchestrators / load balancers
# that expect a fixed health-check path (liveness — no dependency checks).
@app.get("/health", status_code=status.HTTP_200_OK, tags=["system"])
async def unversioned_health() -> dict[str, str]:
    return {"status": "ok"}


@app.get("/health/live", status_code=status.HTTP_200_OK, tags=["system"])
async def liveness() -> dict[str, str]:
    return {"status": "ok"}


@app.get("/health/ready", tags=["system"])
async def readiness_root() -> JSONResponse:
    """Unversioned readiness for orchestrators (DB required; Redis optional)."""
    from app.core.cache import check_redis_connection
    from app.db.session import check_database_connection

    db_ok = await check_database_connection()
    cache_ok = await check_redis_connection()
    body = {
        "status": "ready" if db_ok else "not_ready",
        "dependencies": {
            "database": "ok" if db_ok else "unavailable",
            "cache": "ok" if cache_ok else "unavailable",
        },
    }
    code = status.HTTP_200_OK if db_ok else status.HTTP_503_SERVICE_UNAVAILABLE
    return JSONResponse(status_code=code, content=body)
