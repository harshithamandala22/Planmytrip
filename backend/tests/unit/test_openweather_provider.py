from __future__ import annotations

from datetime import date

import httpx
import pytest

from app.core.exceptions import ProviderUnavailableError, RateLimitedError
from app.providers.weather.openweather import OpenWeatherProvider


@pytest.mark.asyncio
async def test_missing_api_key() -> None:
    provider = OpenWeatherProvider(api_key=None)
    with pytest.raises(ProviderUnavailableError):
        await provider.get_forecast(
            latitude=13.0, longitude=80.0, start_date=date(2026, 8, 15), end_date=date(2026, 8, 15)
        )


@pytest.mark.asyncio
async def test_successful_forecast_mocked(httpx_mock=None) -> None:
    payload = {
        "list": [
            {
                "dt": 1786755600,  # around 2026-08-15
                "main": {"temp": 31.0, "feels_like": 34.0, "humidity": 70},
                "weather": [{"main": "Clear", "description": "clear sky"}],
                "wind": {"speed": 3.0},
                "pop": 0.1,
                "rain": {},
            }
        ]
    }

    def handler(request: httpx.Request) -> httpx.Response:
        assert "appid" in str(request.url)
        return httpx.Response(200, json=payload)

    transport = httpx.MockTransport(handler)
    async with httpx.AsyncClient(transport=transport) as client:
        provider = OpenWeatherProvider(api_key="test-key", http_client=client, cache_ttl_seconds=0)
        # Use a date matching the mocked timestamp approximately — filter may drop;
        # force by using wide range and if empty adjust.
        # 1786755600 -> compute
        from datetime import UTC, datetime

        day = datetime.fromtimestamp(1786755600, tz=UTC).date()
        forecast = await provider.get_forecast(
            latitude=13.08, longitude=80.27, start_date=day, end_date=day
        )
    assert forecast.available
    assert forecast.provider == "openweather"
    assert forecast.hourly
    assert forecast.hourly[0].temperature_c == 31.0


@pytest.mark.asyncio
async def test_timeout_maps_to_provider_unavailable() -> None:
    def handler(request: httpx.Request) -> httpx.Response:
        raise httpx.TimeoutException("timeout")

    transport = httpx.MockTransport(handler)
    async with httpx.AsyncClient(transport=transport) as client:
        provider = OpenWeatherProvider(api_key="test-key", http_client=client, cache_ttl_seconds=0)
        with pytest.raises(ProviderUnavailableError):
            await provider.get_forecast(
                latitude=13.0,
                longitude=80.0,
                start_date=date(2026, 8, 15),
                end_date=date(2026, 8, 15),
            )


@pytest.mark.asyncio
async def test_rate_limit() -> None:
    def handler(request: httpx.Request) -> httpx.Response:
        return httpx.Response(429, json={"message": "rate"})

    transport = httpx.MockTransport(handler)
    async with httpx.AsyncClient(transport=transport) as client:
        provider = OpenWeatherProvider(
            api_key="test-key",
            http_client=client,
            cache_ttl_seconds=0,
            max_retries=0,
        )
        with pytest.raises(RateLimitedError) as exc:
            await provider.get_forecast(
                latitude=13.0,
                longitude=80.0,
                start_date=date(2026, 8, 15),
                end_date=date(2026, 8, 15),
            )
        assert exc.value.status_code == 429
        assert "rate" in exc.value.message.lower() or exc.value.details.get("status") == 429


@pytest.mark.asyncio
async def test_malformed_json() -> None:
    def handler(request: httpx.Request) -> httpx.Response:
        return httpx.Response(200, content=b"not-json", headers={"content-type": "application/json"})

    transport = httpx.MockTransport(handler)
    async with httpx.AsyncClient(transport=transport) as client:
        provider = OpenWeatherProvider(api_key="test-key", http_client=client, cache_ttl_seconds=0)
        with pytest.raises(ProviderUnavailableError):
            await provider.get_forecast(
                latitude=13.0,
                longitude=80.0,
                start_date=date(2026, 8, 15),
                end_date=date(2026, 8, 15),
            )
