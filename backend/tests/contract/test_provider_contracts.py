"""Phase 13: provider adapters satisfy shared contracts under DEMO_MODE."""

from __future__ import annotations

from datetime import date

import pytest

from app.config import Settings
from app.domain.geo import Coordinates
from app.providers.llm.factory import create_llm_provider
from app.providers.places.factory import create_place_provider
from app.providers.routes.factory import create_route_provider
from app.providers.weather.factory import create_weather_provider


@pytest.mark.asyncio
async def test_demo_providers_return_normalized_models() -> None:
    settings = Settings(_env_file=None, demo_mode=True)
    places = create_place_provider(settings)
    routes = create_route_provider(settings)
    weather = create_weather_provider(settings)
    llm = create_llm_provider(settings)

    resolved = await places.resolve_location("Chennai")
    assert resolved.latitude != 0 or resolved.longitude != 0

    catalog = await places.search_places(
        location=Coordinates(latitude=13.08, longitude=80.27),
        query="beach",
        radius_meters=5000,
        limit=5,
    )
    assert catalog
    place_list = list(catalog)[:3]
    matrix = await routes.build_matrix(place_list)
    assert matrix.legs

    forecast = await weather.get_forecast(
        latitude=13.08,
        longitude=80.27,
        start_date=date(2026, 8, 15),
        end_date=date(2026, 8, 16),
    )
    assert forecast.hourly or forecast.daily

    assert llm.is_demo is True
