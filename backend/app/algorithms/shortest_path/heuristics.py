"""Admissible heuristics for A*.

An admissible heuristic never overestimates the remaining cost to the goal.
That property is what preserves A* optimality.

Supported weights:
- DISTANCE: Haversine straight-line km (path length ≥ geodesic).
- TRAVEL_TIME: geodesic km / configured max speed → minutes. Admissible when
  ``max_speed_kmh`` is an upper bound on travel speed used on edges.
- COST: returns 0 (zero heuristic → A* behaves like Dijkstra). A strictly
  positive cost heuristic would require a proven lower bound on cost/km;
  we document and test the zero-heuristic choice instead.
"""

from __future__ import annotations

from typing import Protocol

from app.algorithms.graph.graph import WeightedGraph
from app.algorithms.graph.node import GraphNode
from app.algorithms.graph.types import WeightType
from app.domain.geo import Coordinates, haversine_distance_km


class Heuristic(Protocol):
    """Estimate remaining cost from ``node`` to ``goal`` under a weight type."""

    def estimate(self, node: GraphNode, goal: GraphNode) -> float:
        ...


class GeographicDistanceHeuristic:
    """Straight-line distance in kilometers (admissible for DISTANCE)."""

    def estimate(self, node: GraphNode, goal: GraphNode) -> float:
        return haversine_distance_km(
            Coordinates(latitude=node.latitude, longitude=node.longitude),
            Coordinates(latitude=goal.latitude, longitude=goal.longitude),
        )


class TravelTimeHeuristic:
    """Lower-bound travel time from geodesic distance / max speed.

    Using a *maximum* plausible speed keeps the estimate ≤ any feasible
    driving/walking time derived from longer paths or slower speeds.
    """

    def __init__(self, *, max_speed_kmh: float) -> None:
        if max_speed_kmh <= 0:
            raise ValueError("max_speed_kmh must be positive")
        self._max_speed_kmh = max_speed_kmh

    def estimate(self, node: GraphNode, goal: GraphNode) -> float:
        distance_km = GeographicDistanceHeuristic().estimate(node, goal)
        return (distance_km / self._max_speed_kmh) * 60.0


class ZeroHeuristic:
    """Always returns 0 — A* reduces to Dijkstra (always admissible)."""

    def estimate(self, node: GraphNode, goal: GraphNode) -> float:
        return 0.0


def heuristic_for_weight(
    weight_type: WeightType,
    *,
    max_speed_kmh: float,
) -> Heuristic:
    """Factory selecting an admissible heuristic for the optimization weight."""
    if weight_type is WeightType.DISTANCE:
        return GeographicDistanceHeuristic()
    if weight_type is WeightType.TRAVEL_TIME:
        return TravelTimeHeuristic(max_speed_kmh=max_speed_kmh)
    # COST: no reliable global lower bound without domain assumptions.
    return ZeroHeuristic()


def is_heuristic_admissible_on_graph(
    graph: WeightedGraph,
    heuristic: Heuristic,
    weight_type: WeightType,
    *,
    sample_pairs: list[tuple[str, str]] | None = None,
) -> bool:
    """Best-effort admissibility check on known edges / pairs.

    For every direct edge u→v, requires ``h(u,v) <= edge.weight``.
    This does not prove global admissibility, but catches obvious mistakes
    (e.g. using raw km as a travel-time heuristic).
    """
    nodes = {node.id: node for node in graph.nodes()}
    if sample_pairs is None:
        pairs = [(e.source_id, e.destination_id) for e in graph.edges()]
    else:
        pairs = sample_pairs

    for source_id, dest_id in pairs:
        edge = graph.get_edge(source_id, dest_id)
        if edge is None:
            continue
        estimate = heuristic.estimate(nodes[source_id], nodes[dest_id])
        if estimate > edge.weight(weight_type) + 1e-9:
            return False
    return True
