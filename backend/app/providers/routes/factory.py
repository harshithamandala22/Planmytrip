"""Configuration-driven RouteProvider selection."""

from __future__ import annotations

from functools import lru_cache

from app.config import Settings, get_settings
from app.providers.routes.base import RouteProvider
from app.providers.routes.demo import DemoRouteProvider
from app.providers.routes.google import GoogleRouteProvider
from app.providers.selection import resolve_provider_mode


def create_route_provider(settings: Settings | None = None) -> RouteProvider:
    cfg = settings or get_settings()
    mode = resolve_provider_mode(
        cfg.route_provider, demo_mode=cfg.demo_mode, live_default="google"
    )
    if mode == "demo":
        return DemoRouteProvider()
    return GoogleRouteProvider(
        api_key=cfg.resolved_google_routes_api_key,
        timeout_seconds=cfg.provider_request_timeout_seconds,
        cache_ttl_seconds=cfg.route_cache_ttl_seconds,
        cost_per_km=cfg.google_routes_cost_per_km,
        max_retries=cfg.provider_max_retries,
    )


@lru_cache
def get_route_provider() -> RouteProvider:
    return create_route_provider()


def reset_route_provider_cache() -> None:
    get_route_provider.cache_clear()
