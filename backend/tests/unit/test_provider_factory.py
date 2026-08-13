from __future__ import annotations

from app.config import Settings
from app.providers.places.demo import DemoPlaceProvider
from app.providers.places.factory import create_place_provider
from app.providers.places.google import GooglePlaceProvider


def test_demo_mode_selects_demo_provider() -> None:
    settings = Settings(_env_file=None)
    assert settings.demo_mode is True
    provider = create_place_provider(settings)
    assert isinstance(provider, DemoPlaceProvider)


def test_live_mode_selects_google_provider(monkeypatch) -> None:
    monkeypatch.setenv("DEMO_MODE", "false")
    monkeypatch.setenv("GOOGLE_PLACES_API_KEY", "test-key")
    settings = Settings(_env_file=None)
    provider = create_place_provider(settings)
    assert isinstance(provider, GooglePlaceProvider)
