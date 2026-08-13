"""Aggregates all v1 API routers."""

from __future__ import annotations

from fastapi import APIRouter

from app.api.v1.endpoints import (
    algorithms,
    constraints,
    explanation,
    health,
    locations,
    places,
    routes,
    trips,
    weather,
)

api_router = APIRouter()
api_router.include_router(health.router)
api_router.include_router(locations.router)
api_router.include_router(places.router)
api_router.include_router(routes.router)
api_router.include_router(algorithms.router)
api_router.include_router(trips.router)
api_router.include_router(weather.router)
api_router.include_router(constraints.router)
api_router.include_router(explanation.router)
