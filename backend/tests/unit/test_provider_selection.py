"""DEMO_MODE + per-provider override resolution."""

from __future__ import annotations

import pytest

from app.config import Settings
from app.providers.llm.factory import create_llm_provider, reset_llm_provider_cache
from app.providers.places.factory import create_place_provider, reset_place_provider_cache
from app.providers.routes.factory import create_route_provider, reset_route_provider_cache
from app.providers.selection import resolve_provider_mode
from app.providers.weather.factory import (
    create_weather_provider,
    reset_weather_provider_cache,
)


def test_resolve_provider_mode_auto() -> None:
    assert resolve_provider_mode("auto", demo_mode=True, live_default="google") == "demo"
    assert (
        resolve_provider_mode("auto", demo_mode=False, live_default="google") == "google"
    )
    assert (
        resolve_provider_mode("openweather", demo_mode=True, live_default="openweather")
        == "openweather"
    )


def test_demo_mode_defaults_all_demo(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("DEMO_MODE", "true")
    monkeypatch.setenv("PLACE_PROVIDER", "auto")
    monkeypatch.setenv("ROUTE_PROVIDER", "auto")
    monkeypatch.setenv("WEATHER_PROVIDER", "auto")
    monkeypatch.setenv("LLM_PROVIDER", "auto")
    reset_place_provider_cache()
    reset_route_provider_cache()
    reset_weather_provider_cache()
    reset_llm_provider_cache()
    settings = Settings(_env_file=None)
    assert create_place_provider(settings).name == "demo"
    assert create_route_provider(settings).name == "demo"
    assert create_weather_provider(settings).name == "demo"
    assert create_llm_provider(settings).name == "demo"


def test_mixed_overrides_with_demo_mode(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("DEMO_MODE", "true")
    monkeypatch.setenv("PLACE_PROVIDER", "demo")
    monkeypatch.setenv("ROUTE_PROVIDER", "demo")
    monkeypatch.setenv("WEATHER_PROVIDER", "openweather")
    monkeypatch.setenv("LLM_PROVIDER", "gemini")
    monkeypatch.setenv("GEMINI_API_KEY", "gem-test")
    monkeypatch.setenv("WEATHER_API_KEY", "wx-test")
    reset_place_provider_cache()
    reset_route_provider_cache()
    reset_weather_provider_cache()
    reset_llm_provider_cache()
    settings = Settings(_env_file=None)
    assert create_place_provider(settings).name == "demo"
    assert create_route_provider(settings).name == "demo"
    assert create_weather_provider(settings).name == "openweather"
    assert create_llm_provider(settings).name == "gemini"
