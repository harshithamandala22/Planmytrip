from __future__ import annotations

import math

import pytest

from app.algorithms.graph.graph import WeightedGraph
from app.algorithms.graph.node import GraphNode
from app.algorithms.graph.types import GraphDirection, WeightType
from app.algorithms.shortest_path.dijkstra import dijkstra, reconstruct_path
from app.core.exceptions import ValidationAppError


def _node(node_id: str) -> GraphNode:
    return GraphNode(
        id=node_id,
        place_id=node_id,
        name=node_id.upper(),
        latitude=13.0,
        longitude=80.0,
    )


def _simple_chain() -> WeightedGraph:
    graph = WeightedGraph(direction=GraphDirection.DIRECTED)
    graph.add_nodes([_node("a"), _node("b"), _node("c")])
    graph.add_edge("a", "b", distance_km=1.0, travel_time_minutes=5.0, cost=10.0)
    graph.add_edge("b", "c", distance_km=1.0, travel_time_minutes=5.0, cost=10.0)
    return graph


def test_simple_path() -> None:
    result = dijkstra(_simple_chain(), "a", "c", weight_type=WeightType.DISTANCE)
    assert result.found is True
    assert result.path == ["a", "b", "c"]
    assert result.total_weight == 2.0
    assert result.algorithm == "DIJKSTRA"
    assert result.nodes_explored >= 1
    assert result.execution_time_ms >= 0.0


def test_chooses_shorter_of_two_paths() -> None:
    graph = WeightedGraph(direction=GraphDirection.DIRECTED)
    graph.add_nodes([_node("a"), _node("b"), _node("c"), _node("d")])
    # A → B → C  (distance 10)
    graph.add_edge("a", "b", distance_km=4.0, travel_time_minutes=4.0)
    graph.add_edge("b", "c", distance_km=6.0, travel_time_minutes=6.0)
    # A → D → C  (distance 5)
    graph.add_edge("a", "d", distance_km=2.0, travel_time_minutes=20.0)
    graph.add_edge("d", "c", distance_km=3.0, travel_time_minutes=20.0)

    by_distance = dijkstra(graph, "a", "c", weight_type=WeightType.DISTANCE)
    assert by_distance.path == ["a", "d", "c"]
    assert by_distance.total_weight == 5.0

    by_time = dijkstra(graph, "a", "c", weight_type=WeightType.TRAVEL_TIME)
    assert by_time.path == ["a", "b", "c"]
    assert by_time.total_weight == 10.0


def test_cost_weighting() -> None:
    graph = WeightedGraph(direction=GraphDirection.DIRECTED)
    graph.add_nodes([_node("a"), _node("b"), _node("c")])
    graph.add_edge("a", "b", distance_km=1.0, travel_time_minutes=1.0, cost=100.0)
    graph.add_edge("b", "c", distance_km=1.0, travel_time_minutes=1.0, cost=100.0)
    graph.add_edge("a", "c", distance_km=10.0, travel_time_minutes=10.0, cost=5.0)

    result = dijkstra(graph, "a", "c", weight_type=WeightType.COST)
    assert result.path == ["a", "c"]
    assert result.total_weight == 5.0


def test_start_equals_destination() -> None:
    result = dijkstra(_simple_chain(), "a", "a", weight_type=WeightType.DISTANCE)
    assert result.found is True
    assert result.path == ["a"]
    assert result.total_weight == 0.0
    assert result.total_distance_km == 0.0


def test_disconnected_graph() -> None:
    graph = WeightedGraph(direction=GraphDirection.UNDIRECTED)
    graph.add_nodes([_node("a"), _node("b"), _node("c"), _node("d")])
    graph.add_edge("a", "b", distance_km=1.0, travel_time_minutes=1.0)
    graph.add_edge("b", "c", distance_km=1.0, travel_time_minutes=1.0)
    # D isolated

    result = dijkstra(graph, "a", "d", weight_type=WeightType.DISTANCE)
    assert result.found is False
    assert result.path == []
    assert math.isinf(result.total_weight)
    assert result.message is not None


def test_equal_cost_paths_returns_a_valid_shortest() -> None:
    graph = WeightedGraph(direction=GraphDirection.DIRECTED)
    graph.add_nodes([_node("a"), _node("b"), _node("c"), _node("d")])
    graph.add_edge("a", "b", distance_km=2.0, travel_time_minutes=2.0)
    graph.add_edge("b", "d", distance_km=2.0, travel_time_minutes=2.0)
    graph.add_edge("a", "c", distance_km=2.0, travel_time_minutes=2.0)
    graph.add_edge("c", "d", distance_km=2.0, travel_time_minutes=2.0)

    result = dijkstra(graph, "a", "d", weight_type=WeightType.DISTANCE)
    assert result.found is True
    assert result.total_weight == 4.0
    assert result.path[0] == "a"
    assert result.path[-1] == "d"
    assert len(result.path) == 3


def test_path_reconstruction() -> None:
    predecessors = {"a": None, "b": "a", "c": "b", "d": "c"}
    assert reconstruct_path(predecessors, "a", "d") == ["a", "b", "c", "d"]


def test_empty_graph_rejected() -> None:
    with pytest.raises(ValidationAppError):
        dijkstra(WeightedGraph(), "a", "b")


def test_negative_edge_rejected_before_search() -> None:
    graph = WeightedGraph(direction=GraphDirection.DIRECTED)
    graph.add_nodes([_node("a"), _node("b")])
    with pytest.raises(ValidationAppError):
        graph.add_edge("a", "b", distance_km=-1.0, travel_time_minutes=1.0)
