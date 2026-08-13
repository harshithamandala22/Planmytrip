from __future__ import annotations

import pytest

from app.algorithms.graph.edge import GraphEdge
from app.algorithms.graph.graph import WeightedGraph
from app.algorithms.graph.node import GraphNode
from app.algorithms.graph.types import GraphDirection, WeightType
from app.core.exceptions import NotFoundError, ValidationAppError


def _node(node_id: str, name: str | None = None) -> GraphNode:
    return GraphNode(
        id=node_id,
        place_id=node_id,
        name=name or node_id.upper(),
        latitude=13.0,
        longitude=80.0,
    )


def test_empty_graph() -> None:
    graph = WeightedGraph()
    assert graph.node_count() == 0
    assert graph.edge_count() == 0


def test_one_node() -> None:
    graph = WeightedGraph()
    graph.add_node(_node("a"))
    assert graph.node_count() == 1
    assert list(graph.neighbors("a")) == []


def test_add_undirected_edge_creates_both_directions() -> None:
    graph = WeightedGraph(direction=GraphDirection.UNDIRECTED)
    graph.add_nodes([_node("a"), _node("b")])
    graph.add_edge("a", "b", distance_km=2.0, travel_time_minutes=10.0, cost=5.0)
    assert graph.edge_count() == 2
    assert graph.get_edge("a", "b") is not None
    assert graph.get_edge("b", "a") is not None


def test_directed_edge_is_one_way() -> None:
    graph = WeightedGraph(direction=GraphDirection.DIRECTED)
    graph.add_nodes([_node("a"), _node("b")])
    graph.add_edge("a", "b", distance_km=2.0, travel_time_minutes=10.0)
    assert graph.edge_count() == 1
    assert graph.get_edge("b", "a") is None


def test_duplicate_edge_overwrites() -> None:
    graph = WeightedGraph(direction=GraphDirection.DIRECTED)
    graph.add_nodes([_node("a"), _node("b")])
    graph.add_edge("a", "b", distance_km=2.0, travel_time_minutes=10.0)
    graph.add_edge("a", "b", distance_km=3.0, travel_time_minutes=12.0)
    edge = graph.get_edge("a", "b")
    assert edge is not None
    assert edge.distance_km == 3.0


def test_invalid_node_on_edge() -> None:
    graph = WeightedGraph()
    graph.add_node(_node("a"))
    with pytest.raises(NotFoundError):
        graph.add_edge("a", "missing", distance_km=1.0, travel_time_minutes=5.0)


def test_negative_weight_rejected() -> None:
    with pytest.raises(ValidationAppError):
        GraphEdge(
            source_id="a",
            destination_id="b",
            distance_km=-1.0,
            travel_time_minutes=5.0,
        )


def test_weight_strategy() -> None:
    edge = GraphEdge(
        source_id="a",
        destination_id="b",
        distance_km=4.0,
        travel_time_minutes=12.0,
        cost=30.0,
    )
    assert edge.weight(WeightType.DISTANCE) == 4.0
    assert edge.weight(WeightType.TRAVEL_TIME) == 12.0
    assert edge.weight(WeightType.COST) == 30.0


def test_self_loop_rejected() -> None:
    graph = WeightedGraph()
    graph.add_node(_node("a"))
    with pytest.raises(ValidationAppError):
        graph.add_edge("a", "a", distance_km=1.0, travel_time_minutes=1.0)


def test_metadata() -> None:
    graph = WeightedGraph(direction=GraphDirection.UNDIRECTED)
    graph.add_nodes([_node("a"), _node("b"), _node("c")])
    graph.add_edge("a", "b", distance_km=1.0, travel_time_minutes=2.0)
    meta = graph.metadata()
    assert meta["nodes"] == 3
    assert meta["edges"] == 2
    assert meta["directed"] is False
