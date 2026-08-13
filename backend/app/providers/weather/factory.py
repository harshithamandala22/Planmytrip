"""Configuration-driven WeatherProvider selection."""

from __future__ import annotations

from functools import lru_cache

from app.config import Settings, get_settings
from app.providers.selection import resolve_provider_mode
from app.providers.weather.base import WeatherProvider
from app.providers.weather.demo import DemoWeatherProvider
from app.providers.weather.openweather import OpenWeatherProvider


def create_weather_provider(settings: Settings | None = None) -> WeatherProvider:
    cfg = settings or get_settings()
    mode = resolve_provider_mode(
        cfg.weather_provider, demo_mode=cfg.demo_mode, live_default="openweather"
    )
    if mode in {"demo", "demo_weather"}:
        return DemoWeatherProvider()
    return OpenWeatherProvider(
        api_key=cfg.weather_api_key,
        timeout_seconds=cfg.provider_request_timeout_seconds,
        cache_ttl_seconds=cfg.weather_cache_ttl_seconds,
        max_retries=cfg.provider_max_retries,
    )


@lru_cache
def get_weather_provider() -> WeatherProvider:
    return create_weather_provider()


def reset_weather_provider_cache() -> None:
    get_weather_provider.cache_clear()
