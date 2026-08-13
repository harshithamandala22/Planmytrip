from __future__ import annotations

import pytest

from app.algorithms.graph.graph import WeightedGraph
from app.algorithms.graph.node import GraphNode
from app.algorithms.graph.types import GraphDirection, WeightType
from app.algorithms.shortest_path.dijkstra import dijkstra
from app.algorithms.shortest_path.heuristics import (
    GeographicDistanceHeuristic,
    TravelTimeHeuristic,
    ZeroHeuristic,
    heuristic_for_weight,
    is_heuristic_admissible_on_graph,
)
from app.domain.geo import Coordinates, haversine_distance_km


def _node(node_id: str, lat: float, lng: float) -> GraphNode:
    return GraphNode(
        id=node_id,
        place_id=node_id,
        name=node_id,
        latitude=lat,
        longitude=lng,
    )


def _geo_graph() -> WeightedGraph:
    """Small geographic graph with edge lengths ≥ haversine distances."""
    a = _node("a", 13.0500, 80.2500)
    b = _node("b", 13.0600, 80.2600)
    c = _node("c", 13.0800, 80.2800)
    graph = WeightedGraph(direction=GraphDirection.DIRECTED)
    graph.add_nodes([a, b, c])

    ab = haversine_distance_km(
        Coordinates(latitude=13.0500, longitude=80.2500),
        Coordinates(latitude=13.0600, longitude=80.2600),
    )
    bc = haversine_distance_km(
        Coordinates(latitude=13.0600, longitude=80.2600),
        Coordinates(latitude=13.0800, longitude=80.2800),
    )
    ac = haversine_distance_km(
        Coordinates(latitude=13.0500, longitude=80.2500),
        Coordinates(latitude=13.0800, longitude=80.2800),
    )
    graph.add_edge(
        "a",
        "b",
        distance_km=ab * 1.2,
        travel_time_minutes=(ab * 1.2 / 30) * 60,
    )
    graph.add_edge(
        "b",
        "c",
        distance_km=bc * 1.2,
        travel_time_minutes=(bc * 1.2 / 30) * 60,
    )
    graph.add_edge(
        "a",
        "c",
        distance_km=ac * 1.5,
        travel_time_minutes=(ac * 1.5 / 30) * 60,
    )
    return graph


def test_geographic_heuristic_equals_haversine() -> None:
    a = _node("a", 13.0, 80.0)
    b = _node("b", 13.1, 80.1)
    estimate = GeographicDistanceHeuristic().estimate(a, b)
    expected = haversine_distance_km(
        Coordinates(latitude=13.0, longitude=80.0),
        Coordinates(latitude=13.1, longitude=80.1),
    )
    assert estimate == pytest.approx(expected)


def test_travel_time_heuristic_from_max_speed() -> None:
    a = _node("a", 13.0, 80.0)
    b = _node("b", 13.0, 80.1)
    km = GeographicDistanceHeuristic().estimate(a, b)
    estimate = TravelTimeHeuristic(max_speed_kmh=120.0).estimate(a, b)
    assert estimate == pytest.approx((km / 120.0) * 60.0)


def test_zero_heuristic() -> None:
    assert ZeroHeuristic().estimate(_node("a", 0, 0), _node("b", 1, 1)) == 0.0


def test_factory_selects_heuristics() -> None:
    assert isinstance(
        heuristic_for_weight(WeightType.DISTANCE, max_speed_kmh=100),
        GeographicDistanceHeuristic,
    )
    assert isinstance(
        heuristic_for_weight(WeightType.TRAVEL_TIME, max_speed_kmh=100),
        TravelTimeHeuristic,
    )
    assert isinstance(
        heuristic_for_weight(WeightType.COST, max_speed_kmh=100),
        ZeroHeuristic,
    )


def test_distance_heuristic_never_overestimates_optimal() -> None:
    """h(n, goal) ≤ true remaining optimal distance cost."""
    graph = _geo_graph()
    h = GeographicDistanceHeuristic()
    goal = graph.get_node("c")
    for node in graph.nodes():
        optimal = dijkstra(graph, node.id, "c", weight_type=WeightType.DISTANCE)
        if not optimal.found:
            continue
        estimate = h.estimate(node, goal)
        assert estimate <= optimal.total_weight + 1e-9


def test_travel_time_heuristic_never_overestimates_optimal() -> None:
    graph = _geo_graph()
    h = TravelTimeHeuristic(max_speed_kmh=120.0)
    goal = graph.get_node("c")
    for node in graph.nodes():
        optimal = dijkstra(graph, node.id, "c", weight_type=WeightType.TRAVEL_TIME)
        if not optimal.found:
            continue
        estimate = h.estimate(node, goal)
        assert estimate <= optimal.total_weight + 1e-9


def test_is_heuristic_admissible_on_graph_distance() -> None:
    graph = _geo_graph()
    assert is_heuristic_admissible_on_graph(
        graph, GeographicDistanceHeuristic(), WeightType.DISTANCE
    )


def test_is_heuristic_admissible_on_graph_travel_time() -> None:
    graph = _geo_graph()
    assert is_heuristic_admissible_on_graph(
        graph,
        TravelTimeHeuristic(max_speed_kmh=120.0),
        WeightType.TRAVEL_TIME,
    )
