from __future__ import annotations

from app.config import Settings
from app.providers.routes.demo import DemoRouteProvider
from app.providers.routes.factory import create_route_provider
from app.providers.routes.google import GoogleRouteProvider


def test_demo_mode_selects_demo_route_provider() -> None:
    settings = Settings(_env_file=None)
    assert settings.demo_mode is True
    provider = create_route_provider(settings)
    assert isinstance(provider, DemoRouteProvider)


def test_live_mode_selects_google_route_provider(monkeypatch) -> None:
    monkeypatch.setenv("DEMO_MODE", "false")
    monkeypatch.setenv("GOOGLE_ROUTES_API_KEY", "test-key")
    settings = Settings(_env_file=None)
    provider = create_route_provider(settings)
    assert isinstance(provider, GoogleRouteProvider)


def test_maps_api_key_alias_resolves(monkeypatch) -> None:
    monkeypatch.setenv("DEMO_MODE", "false")
    monkeypatch.setenv("GOOGLE_MAPS_API_KEY", "alias-key")
    monkeypatch.delenv("GOOGLE_ROUTES_API_KEY", raising=False)
    settings = Settings(_env_file=None)
    assert settings.resolved_google_routes_api_key == "alias-key"
