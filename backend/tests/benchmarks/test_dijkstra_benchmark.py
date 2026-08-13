"""Optional Dijkstra benchmark for growing graph sizes.

Skipped in the default suite via pytest marker ``benchmark``. Run with:

    pytest -m benchmark tests/benchmarks
"""

from __future__ import annotations

import math

import pytest

from app.algorithms.graph.graph import WeightedGraph
from app.algorithms.graph.node import GraphNode
from app.algorithms.graph.types import GraphDirection, WeightType
from app.algorithms.shortest_path.dijkstra import dijkstra

pytestmark = pytest.mark.benchmark


def _grid_graph(n: int) -> WeightedGraph:
    """Build an n×n grid graph (approx n² nodes)."""
    side = int(math.sqrt(n))
    if side * side < n:
        side += 1

    graph = WeightedGraph(direction=GraphDirection.UNDIRECTED)
    coords = [(r, c) for r in range(side) for c in range(side)][:n]
    for idx, (r, c) in enumerate(coords):
        graph.add_node(
            GraphNode(
                id=str(idx),
                place_id=str(idx),
                name=f"N{idx}",
                latitude=13.0 + r * 0.01,
                longitude=80.0 + c * 0.01,
            )
        )

    index = {coord: i for i, coord in enumerate(coords)}
    for (r, c), i in index.items():
        for nr, nc in ((r + 1, c), (r, c + 1)):
            if (nr, nc) in index:
                j = index[(nr, nc)]
                graph.add_edge(
                    str(i),
                    str(j),
                    distance_km=1.0,
                    travel_time_minutes=2.0,
                    cost=1.0,
                )
    return graph


@pytest.mark.parametrize("size", [50, 100, 500, 1000])
def test_dijkstra_scales(size: int) -> None:
    graph = _grid_graph(size)
    result = dijkstra(graph, "0", str(size - 1), weight_type=WeightType.DISTANCE)
    assert result.execution_time_ms >= 0
    # Soft sanity: even 1000-node grids should finish well under a second
    assert result.execution_time_ms < 2000
    print(
        f"benchmark nodes={graph.node_count()} edges={graph.edge_count()} "
        f"found={result.found} ms={result.execution_time_ms}"
    )
