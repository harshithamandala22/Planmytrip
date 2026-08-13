from __future__ import annotations

import json

import httpx
import pytest

from app.core.cache import clear_memory_cache
from app.core.exceptions import (
    ProviderUnavailableError,
    RateLimitedError,
    ValidationAppError,
)
from app.domain.enums import TravelMode
from app.providers.places.demo_data import DEMO_PLACES
from app.providers.routes.google import GoogleRouteProvider


@pytest.fixture(autouse=True)
def _clear_cache() -> None:
    clear_memory_cache()
    yield
    clear_memory_cache()


def _places():
    """Stable trio independent of catalog ordering."""
    by_id = {p.provider_place_id: p for p in DEMO_PLACES}
    return [
        by_id["demo:chennai:marina-beach"],
        by_id["demo:chennai:fort-st-george"],
        by_id["demo:chennai:kapaleeshwarar-temple"],
    ]


def _matrix_handler(request: httpx.Request) -> httpx.Response:
    assert "X-Goog-Api-Key" in request.headers
    assert request.headers["X-Goog-Api-Key"] == "test-key"
    assert "key=" not in str(request.url)
    body = json.loads(request.content.decode())
    origins = body["origins"]
    destinations = body["destinations"]
    elements = []
    for oi, _ in enumerate(origins):
        for di, _ in enumerate(destinations):
            if oi == di:
                continue
            elements.append(
                {
                    "originIndex": oi,
                    "destinationIndex": di,
                    "status": {"code": 0},
                    "condition": "ROUTE_EXISTS",
                    "distanceMeters": 2500,
                    "duration": "600s",
                }
            )
    return httpx.Response(200, json=elements)


def _route_handler(request: httpx.Request) -> httpx.Response:
    return httpx.Response(
        200,
        json={
            "routes": [
                {
                    "distanceMeters": 3200,
                    "duration": "720s",
                    # Valid Google sample polyline (3 points).
                    "polyline": {
                        "encodedPolyline": "_p~iF~ps|U_ulLnnqC_mqNvxq`@"
                    },
                }
            ]
        },
    )


async def test_successful_route_matrix() -> None:
    transport = httpx.MockTransport(_matrix_handler)
    async with httpx.AsyncClient(transport=transport) as client:
        provider = GoogleRouteProvider(
            api_key="test-key",
            http_client=client,
            cache_ttl_seconds=0,
            cost_per_km=10.0,
        )
        places = _places()
        matrix = await provider.compute_route_matrix(
            places, places, travel_mode=TravelMode.DRIVING
        )
    assert len(matrix.legs) == 3 * 2
    leg = matrix.legs[0]
    assert leg.distance_km == 2.5
    assert leg.travel_time_minutes == 10.0
    assert leg.cost == 25.0
    assert leg.travel_mode is TravelMode.DRIVING


async def test_successful_single_route() -> None:
    transport = httpx.MockTransport(_route_handler)
    async with httpx.AsyncClient(transport=transport) as client:
        provider = GoogleRouteProvider(api_key="test-key", http_client=client)
        places = _places()
        leg = await provider.compute_route(places[0], places[1])
    assert leg.distance_km == 3.2
    assert leg.travel_time_minutes == 12.0


async def test_invalid_response() -> None:
    def handler(request: httpx.Request) -> httpx.Response:
        return httpx.Response(200, json={"unexpected": True})

    transport = httpx.MockTransport(handler)
    async with httpx.AsyncClient(transport=transport) as client:
        provider = GoogleRouteProvider(
            api_key="test-key", http_client=client, cache_ttl_seconds=0
        )
        with pytest.raises(ProviderUnavailableError):
            await provider.compute_route_matrix(_places(), _places())


async def test_api_error_invalid_key() -> None:
    def handler(request: httpx.Request) -> httpx.Response:
        return httpx.Response(403, json={"error": {"message": "secret"}})

    transport = httpx.MockTransport(handler)
    async with httpx.AsyncClient(transport=transport) as client:
        provider = GoogleRouteProvider(
            api_key="bad-key", http_client=client, cache_ttl_seconds=0
        )
        with pytest.raises(ProviderUnavailableError) as exc:
            await provider.build_matrix(_places())
    assert "API key" in exc.value.message
    assert "secret" not in str(exc.value.details)
    assert "bad-key" not in str(exc.value.details)


async def test_rate_limit() -> None:
    def handler(request: httpx.Request) -> httpx.Response:
        return httpx.Response(429, json={"error": {"status": "RESOURCE_EXHAUSTED"}})

    transport = httpx.MockTransport(handler)
    async with httpx.AsyncClient(transport=transport) as client:
        provider = GoogleRouteProvider(
            api_key="test-key",
            http_client=client,
            cache_ttl_seconds=0,
            max_retries=0,
        )
        with pytest.raises(RateLimitedError) as exc:
            await provider.build_matrix(_places())
    assert exc.value.status_code == 429
    assert exc.value.details.get("reason") == "rate_limited"


async def test_timeout() -> None:
    def handler(request: httpx.Request) -> httpx.Response:
        raise httpx.TimeoutException("timed out")

    transport = httpx.MockTransport(handler)
    async with httpx.AsyncClient(transport=transport) as client:
        provider = GoogleRouteProvider(
            api_key="test-key", http_client=client, cache_ttl_seconds=0
        )
        with pytest.raises(ProviderUnavailableError) as exc:
            await provider.build_matrix(_places())
    assert exc.value.details.get("reason") == "timeout"


async def test_missing_key() -> None:
    provider = GoogleRouteProvider(api_key=None)
    with pytest.raises(ProviderUnavailableError) as exc:
        await provider.build_matrix(_places())
    assert "not configured" in exc.value.message.lower()


async def test_unsupported_travel_mode() -> None:
    provider = GoogleRouteProvider(api_key="test-key")
    with pytest.raises(ValidationAppError):
        await provider.compute_route_matrix(
            _places(), _places(), travel_mode=TravelMode.UNKNOWN
        )


async def test_matrix_uses_cache_on_second_call() -> None:
    calls = {"count": 0}

    def handler(request: httpx.Request) -> httpx.Response:
        calls["count"] += 1
        return _matrix_handler(request)

    transport = httpx.MockTransport(handler)
    async with httpx.AsyncClient(transport=transport) as client:
        provider = GoogleRouteProvider(
            api_key="test-key", http_client=client, cache_ttl_seconds=300
        )
        places = _places()
        first = await provider.build_matrix(places)
        second = await provider.build_matrix(places)
    assert first.legs == second.legs
    assert calls["count"] == 1


async def test_invalid_request_maps_to_validation() -> None:
    def handler(request: httpx.Request) -> httpx.Response:
        return httpx.Response(400, json={"error": {"message": "bad request body"}})

    transport = httpx.MockTransport(handler)
    async with httpx.AsyncClient(transport=transport) as client:
        provider = GoogleRouteProvider(
            api_key="test-key", http_client=client, cache_ttl_seconds=0
        )
        with pytest.raises(ValidationAppError):
            await provider.build_matrix(_places())
