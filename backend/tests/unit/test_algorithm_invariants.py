"""Phase 13: algorithm invariants (path cost, optimality, 2-opt safety)."""

from __future__ import annotations

from app.algorithms.constants import FLOAT_TOLERANCE
from app.algorithms.graph.graph import WeightedGraph
from app.algorithms.graph.node import GraphNode
from app.algorithms.graph.types import GraphDirection, WeightType
from app.algorithms.shortest_path.astar import astar
from app.algorithms.shortest_path.dijkstra import dijkstra
from app.algorithms.tsp.base import (
    NearestNeighborOptimizer,
    NearestNeighborTwoOptOptimizer,
    TspDpBitmaskOptimizer,
)
from tests.unit.tsp_fixtures import known_asymmetric_matrix, open_problem, poor_open_route_matrix


def _node(node_id: str, lat: float, lon: float) -> GraphNode:
    return GraphNode(
        id=node_id,
        place_id=node_id,
        name=node_id.upper(),
        latitude=lat,
        longitude=lon,
    )


def _diamond() -> WeightedGraph:
    graph = WeightedGraph(direction=GraphDirection.DIRECTED)
    graph.add_nodes(
        [
            _node("a", 0.0, 0.0),
            _node("b", 0.0, 1.0),
            _node("c", 1.0, 0.0),
            _node("d", 1.0, 1.0),
        ]
    )
    graph.add_edge("a", "b", distance_km=1.0, travel_time_minutes=10.0, cost=10.0)
    graph.add_edge("a", "c", distance_km=2.0, travel_time_minutes=20.0, cost=20.0)
    graph.add_edge("b", "d", distance_km=1.0, travel_time_minutes=10.0, cost=10.0)
    graph.add_edge("c", "d", distance_km=1.0, travel_time_minutes=5.0, cost=5.0)
    return graph


def test_dijkstra_path_cost_matches_edge_sum() -> None:
    graph = _diamond()
    result = dijkstra(graph, "a", "d", weight_type=WeightType.DISTANCE)
    assert result.found
    assert len(result.path) >= 2
    assert result.path[0] == "a"
    assert result.path[-1] == "d"
    total = 0.0
    for i in range(len(result.path) - 1):
        edge = graph.get_edge(result.path[i], result.path[i + 1])
        assert edge is not None
        total += edge.distance_km
    assert abs(result.total_weight - total) <= FLOAT_TOLERANCE


def test_astar_matches_dijkstra_with_admissible_heuristic() -> None:
    graph = _diamond()
    d = dijkstra(graph, "a", "d", weight_type=WeightType.DISTANCE)
    a = astar(graph, "a", "d", weight_type=WeightType.DISTANCE)
    assert d.found and a.found
    assert abs(d.total_weight - a.total_weight) <= FLOAT_TOLERANCE


def test_tsp_dp_not_worse_than_nn_and_visits_all() -> None:
    matrix = known_asymmetric_matrix()
    problem = open_problem()
    dp = TspDpBitmaskOptimizer().optimize(problem, matrix)
    nn = NearestNeighborOptimizer().optimize(problem, matrix)
    assert dp.feasible and nn.feasible
    assert dp.total_weight <= nn.total_weight + FLOAT_TOLERANCE
    assert dp.route[0] == "S"
    assert dp.route[-1] == "T"
    assert set(dp.ordered_stops) == {"A", "B"}
    assert len(dp.ordered_stops) == len(set(dp.ordered_stops))


def test_two_opt_never_worsens_and_preserves_endpoints() -> None:
    matrix = poor_open_route_matrix()
    problem = open_problem(stops=["A", "B", "C"])
    nn = NearestNeighborOptimizer().optimize(problem, matrix)
    improved = NearestNeighborTwoOptOptimizer(max_iterations=100).optimize(
        problem, matrix
    )
    assert nn.feasible and improved.feasible
    assert improved.final_cost is not None and improved.initial_cost is not None
    assert improved.final_cost <= improved.initial_cost + FLOAT_TOLERANCE
    assert improved.route[0] == "S"
    assert improved.route[-1] == "T"
    assert set(improved.ordered_stops) == {"A", "B", "C"}
