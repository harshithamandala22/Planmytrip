"""Phase 14: Google Places provider (mocked HTTP)."""

from __future__ import annotations

import httpx
import pytest

from app.core.cache import clear_memory_cache
from app.core.exceptions import NotFoundError, ProviderUnavailableError, RateLimitedError
from app.domain.geo import Coordinates
from app.providers.places.google import GooglePlaceProvider


@pytest.fixture(autouse=True)
def _clear_cache() -> None:
    clear_memory_cache()


@pytest.mark.asyncio
async def test_missing_api_key() -> None:
    provider = GooglePlaceProvider(api_key=None, max_retries=0)
    with pytest.raises(ProviderUnavailableError) as exc:
        await provider.resolve_location("Chennai")
    assert "API key" in exc.value.message
    assert "secret" not in str(exc.value.details).lower()


@pytest.mark.asyncio
async def test_resolve_location_success() -> None:
    def handler(request: httpx.Request) -> httpx.Response:
        assert "geocode" in str(request.url)
        assert "key=" in str(request.url)
        return httpx.Response(
            200,
            json={
                "status": "OK",
                "results": [
                    {
                        "place_id": "geo-chennai",
                        "formatted_address": "Chennai, Tamil Nadu, India",
                        "geometry": {"location": {"lat": 13.08, "lng": 80.27}},
                    }
                ],
            },
        )

    transport = httpx.MockTransport(handler)
    async with httpx.AsyncClient(transport=transport) as client:
        provider = GooglePlaceProvider(
            api_key="test-key", http_client=client, cache_ttl_seconds=0, max_retries=0
        )
        loc = await provider.resolve_location("Chennai")
    assert loc.name.startswith("Chennai")
    assert loc.latitude == pytest.approx(13.08)
    assert "test-key" not in loc.model_dump_json()


@pytest.mark.asyncio
async def test_search_places_nearby() -> None:
    def handler(request: httpx.Request) -> httpx.Response:
        return httpx.Response(
            200,
            json={
                "status": "OK",
                "results": [
                    {
                        "place_id": "p1",
                        "name": "Marina Beach",
                        "vicinity": "Chennai",
                        "types": ["tourist_attraction", "natural_feature"],
                        "rating": 4.5,
                        "user_ratings_total": 1200,
                        "geometry": {"location": {"lat": 13.05, "lng": 80.28}},
                    }
                ],
            },
        )

    transport = httpx.MockTransport(handler)
    async with httpx.AsyncClient(transport=transport) as client:
        provider = GooglePlaceProvider(
            api_key="test-key", http_client=client, cache_ttl_seconds=0, max_retries=0
        )
        places = await provider.search_places(
            location=Coordinates(latitude=13.08, longitude=80.27),
            radius_meters=5000,
            limit=5,
        )
    assert len(places) == 1
    assert places[0].name == "Marina Beach"
    assert places[0].provider.value == "google"


@pytest.mark.asyncio
async def test_rate_limit_status() -> None:
    def handler(request: httpx.Request) -> httpx.Response:
        return httpx.Response(200, json={"status": "OVER_QUERY_LIMIT", "results": []})

    transport = httpx.MockTransport(handler)
    async with httpx.AsyncClient(transport=transport) as client:
        provider = GooglePlaceProvider(
            api_key="test-key", http_client=client, cache_ttl_seconds=0, max_retries=0
        )
        with pytest.raises(RateLimitedError):
            await provider.resolve_location("RateLimitCity")


@pytest.mark.asyncio
async def test_zero_results_not_found() -> None:
    def handler(request: httpx.Request) -> httpx.Response:
        return httpx.Response(200, json={"status": "ZERO_RESULTS", "results": []})

    transport = httpx.MockTransport(handler)
    async with httpx.AsyncClient(transport=transport) as client:
        provider = GooglePlaceProvider(
            api_key="test-key", http_client=client, cache_ttl_seconds=0, max_retries=0
        )
        with pytest.raises(NotFoundError):
            await provider.resolve_location("Nowhereville")
