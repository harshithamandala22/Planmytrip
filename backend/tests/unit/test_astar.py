from __future__ import annotations

import math

import pytest

from app.algorithms.graph.graph import WeightedGraph
from app.algorithms.graph.node import GraphNode
from app.algorithms.graph.types import GraphDirection, WeightType
from app.algorithms.shortest_path.astar import astar
from app.algorithms.shortest_path.base import (
    ShortestPathAlgorithmName,
    get_shortest_path_algorithm,
)
from app.algorithms.shortest_path.dijkstra import dijkstra
from app.algorithms.shortest_path.heuristics import ZeroHeuristic
from app.core.exceptions import ValidationAppError


def _node(node_id: str, lat: float = 13.0, lng: float = 80.0) -> GraphNode:
    return GraphNode(
        id=node_id,
        place_id=node_id,
        name=node_id.upper(),
        latitude=lat,
        longitude=lng,
    )


def _simple_chain() -> WeightedGraph:
    graph = WeightedGraph(direction=GraphDirection.DIRECTED)
    graph.add_nodes([_node("a", 13.0, 80.0), _node("b", 13.01, 80.01), _node("c", 13.02, 80.02)])
    graph.add_edge("a", "b", distance_km=1.0, travel_time_minutes=5.0, cost=10.0)
    graph.add_edge("b", "c", distance_km=1.0, travel_time_minutes=5.0, cost=10.0)
    return graph


def test_simple_path() -> None:
    result = astar(_simple_chain(), "a", "c", weight_type=WeightType.DISTANCE)
    assert result.found is True
    assert result.path == ["a", "b", "c"]
    assert result.total_weight == 2.0
    assert result.algorithm == "ASTAR"
    assert result.exploration_order[0] == "a"
    assert "c" in result.exploration_order


def test_multiple_routes_prefers_optimal() -> None:
    graph = WeightedGraph(direction=GraphDirection.DIRECTED)
    graph.add_nodes(
        [
            _node("a", 13.0, 80.0),
            _node("b", 13.01, 80.0),
            _node("c", 13.02, 80.0),
            _node("d", 13.01, 80.02),
        ]
    )
    graph.add_edge("a", "b", distance_km=4.0, travel_time_minutes=4.0)
    graph.add_edge("b", "c", distance_km=6.0, travel_time_minutes=6.0)
    graph.add_edge("a", "d", distance_km=2.0, travel_time_minutes=20.0)
    graph.add_edge("d", "c", distance_km=3.0, travel_time_minutes=20.0)

    by_distance = astar(graph, "a", "c", weight_type=WeightType.DISTANCE)
    assert by_distance.path == ["a", "d", "c"]
    assert by_distance.total_weight == 5.0

    by_time = astar(graph, "a", "c", weight_type=WeightType.TRAVEL_TIME)
    assert by_time.path == ["a", "b", "c"]
    assert by_time.total_weight == 10.0


def test_same_start_end() -> None:
    result = astar(_simple_chain(), "a", "a", weight_type=WeightType.DISTANCE)
    assert result.found is True
    assert result.path == ["a"]
    assert result.total_weight == 0.0


def test_unreachable_destination() -> None:
    graph = WeightedGraph(direction=GraphDirection.DIRECTED)
    graph.add_nodes([_node("a"), _node("b"), _node("c")])
    graph.add_edge("a", "b", distance_km=1.0, travel_time_minutes=1.0)
    result = astar(graph, "a", "c", weight_type=WeightType.DISTANCE)
    assert result.found is False
    assert math.isinf(result.total_weight)


def test_equal_cost_routes() -> None:
    graph = WeightedGraph(direction=GraphDirection.DIRECTED)
    graph.add_nodes([_node("a"), _node("b"), _node("c"), _node("d")])
    graph.add_edge("a", "b", distance_km=2.0, travel_time_minutes=2.0)
    graph.add_edge("b", "c", distance_km=2.0, travel_time_minutes=2.0)
    graph.add_edge("a", "d", distance_km=2.0, travel_time_minutes=2.0)
    graph.add_edge("d", "c", distance_km=2.0, travel_time_minutes=2.0)

    result = astar(graph, "a", "c", weight_type=WeightType.DISTANCE)
    assert result.found is True
    assert result.total_weight == 4.0
    assert result.path[0] == "a"
    assert result.path[-1] == "c"


@pytest.mark.parametrize(
    "weight",
    [WeightType.DISTANCE, WeightType.TRAVEL_TIME, WeightType.COST],
)
def test_matches_dijkstra_cost(weight: WeightType) -> None:
    graph = WeightedGraph(direction=GraphDirection.DIRECTED)
    graph.add_nodes(
        [
            _node("a", 13.0, 80.0),
            _node("b", 13.02, 80.01),
            _node("c", 13.04, 80.02),
            _node("d", 13.01, 80.03),
        ]
    )
    graph.add_edge("a", "b", distance_km=3.0, travel_time_minutes=8.0, cost=30.0)
    graph.add_edge("b", "c", distance_km=4.0, travel_time_minutes=9.0, cost=40.0)
    graph.add_edge("a", "d", distance_km=5.0, travel_time_minutes=6.0, cost=10.0)
    graph.add_edge("d", "c", distance_km=2.0, travel_time_minutes=7.0, cost=15.0)

    d = dijkstra(graph, "a", "c", weight_type=weight)
    a = astar(graph, "a", "c", weight_type=weight, max_speed_kmh=120.0)
    assert d.found is a.found is True
    assert a.total_weight == pytest.approx(d.total_weight, abs=1e-9)


def test_zero_heuristic_matches_dijkstra_exploration_shape() -> None:
    graph = _simple_chain()
    d = dijkstra(graph, "a", "c", weight_type=WeightType.DISTANCE)
    a = astar(
        graph,
        "a",
        "c",
        weight_type=WeightType.DISTANCE,
        heuristic=ZeroHeuristic(),
    )
    assert a.total_weight == d.total_weight
    assert a.nodes_explored == d.nodes_explored


def test_cost_uses_zero_heuristic_via_factory() -> None:
    graph = WeightedGraph(direction=GraphDirection.DIRECTED)
    graph.add_nodes([_node("a"), _node("b"), _node("c")])
    graph.add_edge("a", "b", distance_km=1.0, travel_time_minutes=1.0, cost=100.0)
    graph.add_edge("b", "c", distance_km=1.0, travel_time_minutes=1.0, cost=100.0)
    graph.add_edge("a", "c", distance_km=10.0, travel_time_minutes=10.0, cost=5.0)

    result = astar(graph, "a", "c", weight_type=WeightType.COST)
    assert result.path == ["a", "c"]
    assert result.total_weight == 5.0
    assert result.metadata.get("heuristic") == "ZeroHeuristic"


def test_empty_graph_raises() -> None:
    graph = WeightedGraph()
    with pytest.raises(ValidationAppError):
        astar(graph, "a", "b")


def test_algorithm_strategy_selects_astar() -> None:
    solver = get_shortest_path_algorithm(ShortestPathAlgorithmName.ASTAR)
    result = solver.find_path(
        _simple_chain(), "a", "c", weight_type=WeightType.DISTANCE
    )
    assert result.algorithm == "ASTAR"
    assert result.found is True


def test_complete_directed_graph() -> None:
    graph = WeightedGraph(direction=GraphDirection.DIRECTED)
    nodes = [_node("a", 13.0, 80.0), _node("b", 13.1, 80.0), _node("c", 13.2, 80.0)]
    graph.add_nodes(nodes)
    for src in ("a", "b", "c"):
        for dst in ("a", "b", "c"):
            if src == dst:
                continue
            graph.add_edge(src, dst, distance_km=1.0, travel_time_minutes=2.0, cost=3.0)

    d = dijkstra(graph, "a", "c", weight_type=WeightType.TRAVEL_TIME)
    a = astar(graph, "a", "c", weight_type=WeightType.TRAVEL_TIME)
    assert a.total_weight == pytest.approx(d.total_weight)
    assert a.path == ["a", "c"]
