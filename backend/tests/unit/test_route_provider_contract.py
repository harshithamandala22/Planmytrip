"""Reusable RouteProvider contract tests for Demo and Google adapters."""

from __future__ import annotations

import json
from collections.abc import AsyncIterator

import httpx
import pytest

from app.core.cache import clear_memory_cache
from app.core.exceptions import ValidationAppError
from app.domain.enums import TravelMode
from app.domain.route import RouteMatrix
from app.providers.places.demo_data import DEMO_PLACES
from app.providers.routes.base import RouteProvider
from app.providers.routes.demo import DemoRouteProvider
from app.providers.routes.google import GoogleRouteProvider


@pytest.fixture(autouse=True)
def _clear_cache() -> None:
    clear_memory_cache()
    yield
    clear_memory_cache()


def _matrix_transport() -> httpx.MockTransport:
    def handler(request: httpx.Request) -> httpx.Response:
        body = json.loads(request.content.decode())
        elements = []
        for oi, _ in enumerate(body["origins"]):
            for di, _ in enumerate(body["destinations"]):
                if oi == di:
                    continue
                elements.append(
                    {
                        "originIndex": oi,
                        "destinationIndex": di,
                        "status": {"code": 0},
                        "condition": "ROUTE_EXISTS",
                        "distanceMeters": 1000 + oi * 100 + di,
                        "duration": f"{120 + oi + di}s",
                    }
                )
        return httpx.Response(200, json=elements)

    return httpx.MockTransport(handler)


@pytest.fixture
def demo_provider() -> DemoRouteProvider:
    return DemoRouteProvider()


@pytest.fixture
async def google_provider() -> AsyncIterator[GoogleRouteProvider]:
    async with httpx.AsyncClient(transport=_matrix_transport()) as client:
        yield GoogleRouteProvider(
            api_key="test-key", http_client=client, cache_ttl_seconds=60
        )


async def _assert_build_matrix_contract(provider: RouteProvider) -> None:
    places = list(DEMO_PLACES[:3])
    matrix = await provider.build_matrix(places, travel_mode=TravelMode.DRIVING)
    assert isinstance(matrix, RouteMatrix)
    assert len(matrix.place_ids) == 3
    assert len(matrix.legs) == 3 * 2
    for leg in matrix.legs:
        assert leg.distance_km > 0
        assert leg.travel_time_minutes > 0
        assert leg.origin_place_id != leg.destination_place_id
        assert leg.travel_mode is TravelMode.DRIVING


async def _assert_compute_route_matrix_contract(provider: RouteProvider) -> None:
    origins = list(DEMO_PLACES[:2])
    destinations = list(DEMO_PLACES[1:3])
    matrix = await provider.compute_route_matrix(
        origins, destinations, travel_mode=TravelMode.WALKING
    )
    assert len(matrix.legs) >= 1
    for leg in matrix.legs:
        assert leg.travel_mode is TravelMode.WALKING


async def test_demo_build_matrix_contract(demo_provider: DemoRouteProvider) -> None:
    await _assert_build_matrix_contract(demo_provider)


async def test_google_build_matrix_contract(google_provider: GoogleRouteProvider) -> None:
    await _assert_build_matrix_contract(google_provider)


async def test_demo_compute_route_matrix_contract(demo_provider: DemoRouteProvider) -> None:
    await _assert_compute_route_matrix_contract(demo_provider)


async def test_google_compute_route_matrix_contract(
    google_provider: GoogleRouteProvider,
) -> None:
    await _assert_compute_route_matrix_contract(google_provider)


async def test_demo_build_matrix_requires_two_places(
    demo_provider: DemoRouteProvider,
) -> None:
    with pytest.raises(ValidationAppError):
        await demo_provider.build_matrix([DEMO_PLACES[0]])


async def test_google_build_matrix_requires_two_places(
    google_provider: GoogleRouteProvider,
) -> None:
    with pytest.raises(ValidationAppError):
        await google_provider.build_matrix([DEMO_PLACES[0]])
