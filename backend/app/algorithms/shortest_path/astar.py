"""A* shortest-path algorithm (own implementation).

Uses the same adjacency-list graph and binary min-heap as Dijkstra, plus an
admissible geographic / travel-time heuristic to guide expansion toward the
goal.

Complexity (binary heap, same asymptotic class as Dijkstra):
    Time:  O((V + E) log V)
    Space: O(V + E)

With an admissible heuristic, A* returns an optimal path. With a zero
heuristic it is equivalent to Dijkstra.
"""

from __future__ import annotations

import math
import time
from typing import Final

from app.algorithms.graph.graph import WeightedGraph
from app.algorithms.graph.priority_queue import PriorityQueue
from app.algorithms.graph.types import WeightType
from app.algorithms.shortest_path.dijkstra import reconstruct_path
from app.algorithms.shortest_path.heuristics import Heuristic, heuristic_for_weight
from app.algorithms.shortest_path.result import ShortestPathResult
from app.core.exceptions import ValidationAppError

ALGORITHM_NAME: Final[str] = "ASTAR"


def astar(
    graph: WeightedGraph,
    start_id: str,
    destination_id: str,
    *,
    weight_type: WeightType = WeightType.TRAVEL_TIME,
    heuristic: Heuristic | None = None,
    max_speed_kmh: float = 120.0,
) -> ShortestPathResult:
    """Compute the shortest path from ``start_id`` to ``destination_id`` via A*."""
    if graph.node_count() == 0:
        raise ValidationAppError(
            "Cannot run A* on an empty graph.",
            details={"operation": "astar"},
        )

    start = graph.get_node(start_id)
    destination = graph.get_node(destination_id)
    h = heuristic or heuristic_for_weight(weight_type, max_speed_kmh=max_speed_kmh)

    started = time.perf_counter()

    if start_id == destination_id:
        elapsed_ms = (time.perf_counter() - started) * 1000.0
        return ShortestPathResult(
            algorithm=ALGORITHM_NAME,
            found=True,
            path=[start_id],
            path_names=[start.name],
            total_weight=0.0,
            weight_type=weight_type,
            total_distance_km=0.0,
            total_travel_time_minutes=0.0,
            total_cost=0.0,
            nodes_explored=1,
            execution_time_ms=round(elapsed_ms, 4),
            message="Start and destination are the same node.",
            exploration_order=[start_id],
            metadata={"weight_type": weight_type.value, "heuristic": type(h).__name__},
        )

    g_score: dict[str, float] = {node.id: math.inf for node in graph.nodes()}
    predecessors: dict[str, str | None] = {node.id: None for node in graph.nodes()}
    g_score[start_id] = 0.0

    # Priority queue ordered by f = g + h
    open_set: PriorityQueue[str] = PriorityQueue()
    open_set.push(start_id, h.estimate(start, destination))

    settled: set[str] = set()
    exploration_order: list[str] = []
    nodes_explored = 0

    while not open_set.is_empty():
        current_id, _f = open_set.pop_min()
        if current_id in settled:
            continue
        settled.add(current_id)
        exploration_order.append(current_id)
        nodes_explored += 1

        if current_id == destination_id:
            break

        current_g = g_score[current_id]
        for edge in graph.neighbors(current_id):
            neighbor_id = edge.destination_id
            if neighbor_id in settled:
                continue
            tentative = current_g + edge.weight(weight_type)
            if tentative < g_score[neighbor_id]:
                g_score[neighbor_id] = tentative
                predecessors[neighbor_id] = current_id
                neighbor = graph.get_node(neighbor_id)
                f_score = tentative + h.estimate(neighbor, destination)
                open_set.push(neighbor_id, f_score)

    elapsed_ms = (time.perf_counter() - started) * 1000.0

    if math.isinf(g_score[destination_id]):
        return ShortestPathResult(
            algorithm=ALGORITHM_NAME,
            found=False,
            path=[],
            path_names=[],
            total_weight=math.inf,
            weight_type=weight_type,
            total_distance_km=0.0,
            total_travel_time_minutes=0.0,
            total_cost=0.0,
            nodes_explored=nodes_explored,
            execution_time_ms=round(elapsed_ms, 4),
            message=f"No path from '{start.name}' to '{destination.name}'.",
            exploration_order=exploration_order,
            metadata={
                "weight_type": weight_type.value,
                "heuristic": type(h).__name__,
                "start_id": start_id,
                "destination_id": destination_id,
            },
        )

    path = reconstruct_path(predecessors, start_id, destination_id)
    path_names = [graph.get_node(node_id).name for node_id in path]
    totals = graph.path_totals(path)

    return ShortestPathResult(
        algorithm=ALGORITHM_NAME,
        found=True,
        path=path,
        path_names=path_names,
        total_weight=g_score[destination_id],
        weight_type=weight_type,
        total_distance_km=totals["total_distance_km"],
        total_travel_time_minutes=totals["total_travel_time_minutes"],
        total_cost=totals["total_cost"],
        nodes_explored=nodes_explored,
        execution_time_ms=round(elapsed_ms, 4),
        exploration_order=exploration_order,
        metadata={
            "weight_type": weight_type.value,
            "heuristic": type(h).__name__,
            "settled_nodes": len(settled),
        },
    )
