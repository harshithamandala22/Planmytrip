from __future__ import annotations

import pytest

from app.algorithms.graph.builder import build_weighted_graph
from app.providers.places.demo_data import DEMO_PLACES
from app.providers.routes.demo import DemoRouteProvider


@pytest.fixture
def provider() -> DemoRouteProvider:
    return DemoRouteProvider()


async def test_matrix_is_deterministic(provider: DemoRouteProvider) -> None:
    places = list(DEMO_PLACES[:5])
    first = await provider.build_matrix(places)
    second = await provider.build_matrix(places)
    assert first.legs == second.legs
    assert len(first.legs) == 5 * 4


async def test_build_graph_from_demo_matrix(provider: DemoRouteProvider) -> None:
    places = list(DEMO_PLACES[:4])
    matrix = await provider.build_matrix(places)
    graph = build_weighted_graph(places, matrix)
    assert graph.node_count() == 4
    assert graph.edge_count() == 12  # directed complete graph without self-loops
    assert graph.is_directed is True


async def test_matrix_requires_two_places(provider: DemoRouteProvider) -> None:
    from app.core.exceptions import ValidationAppError

    with pytest.raises(ValidationAppError):
        await provider.build_matrix([DEMO_PLACES[0]])
