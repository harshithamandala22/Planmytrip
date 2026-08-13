"""Configuration-driven PlaceProvider selection.

Callers must never instantiate Demo/Google providers directly based on
scattered `if DEMO_MODE` checks. All selection goes through
`get_place_provider()` so the rest of the application stays provider-agnostic.
"""

from __future__ import annotations

from functools import lru_cache

from app.config import Settings, get_settings
from app.providers.places.base import PlaceProvider
from app.providers.places.demo import DemoPlaceProvider
from app.providers.places.google import GooglePlaceProvider
from app.providers.selection import resolve_provider_mode


def create_place_provider(settings: Settings | None = None) -> PlaceProvider:
    """Build the PlaceProvider indicated by current settings."""
    cfg = settings or get_settings()
    mode = resolve_provider_mode(
        cfg.place_provider, demo_mode=cfg.demo_mode, live_default="google"
    )
    if mode == "demo":
        return DemoPlaceProvider()
    return GooglePlaceProvider(
        api_key=cfg.google_places_api_key,
        timeout_seconds=cfg.provider_request_timeout_seconds,
        cache_ttl_seconds=cfg.cache_default_ttl_seconds,
        max_retries=cfg.provider_max_retries,
        default_visit_duration_minutes=cfg.default_visit_duration_minutes,
    )


@lru_cache
def get_place_provider() -> PlaceProvider:
    """Process-scoped PlaceProvider singleton (FastAPI dependency target)."""
    return create_place_provider()


def reset_place_provider_cache() -> None:
    """Clear the cached provider (used by tests when settings change)."""
    get_place_provider.cache_clear()
