"""Dijkstra's shortest-path algorithm (own implementation).

Uses an adjacency-list graph and a binary min-heap priority queue.

Complexity (binary heap):
    Time:  O((V + E) log V)
    Space: O(V + E)

Dijkstra repeatedly selects the currently cheapest unsettled node and
relaxes its outgoing edges. It does **not** support negative edge weights;
the graph/edge layer rejects negatives before search begins.

This module has zero imports from providers, HTTP clients, or the LLM.
"""

from __future__ import annotations

import math
import time
from typing import Final

from app.algorithms.graph.graph import WeightedGraph
from app.algorithms.graph.priority_queue import PriorityQueue
from app.algorithms.graph.types import WeightType
from app.algorithms.shortest_path.result import ShortestPathResult
from app.core.exceptions import NotFoundError, ValidationAppError

ALGORITHM_NAME: Final[str] = "DIJKSTRA"


def dijkstra(
    graph: WeightedGraph,
    start_id: str,
    destination_id: str,
    *,
    weight_type: WeightType = WeightType.TRAVEL_TIME,
) -> ShortestPathResult:
    """Compute the shortest path from ``start_id`` to ``destination_id``.

    Returns a structured result even when no path exists (`found=False`).
    """
    if graph.node_count() == 0:
        raise ValidationAppError(
            "Cannot run Dijkstra on an empty graph.",
            details={"operation": "dijkstra"},
        )

    start = graph.get_node(start_id)
    destination = graph.get_node(destination_id)

    started = time.perf_counter()

    # Trivial case: start == destination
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
            metadata={"weight_type": weight_type.value},
        )

    distances: dict[str, float] = {node.id: math.inf for node in graph.nodes()}
    predecessors: dict[str, str | None] = {node.id: None for node in graph.nodes()}
    distances[start_id] = 0.0

    pq: PriorityQueue[str] = PriorityQueue()
    pq.push(start_id, 0.0)

    settled: set[str] = set()
    exploration_order: list[str] = []
    nodes_explored = 0

    while not pq.is_empty():
        current_id, current_dist = pq.pop_min()
        if current_id in settled:
            continue
        settled.add(current_id)
        exploration_order.append(current_id)
        nodes_explored += 1

        if current_id == destination_id:
            break

        for edge in graph.neighbors(current_id):
            neighbor_id = edge.destination_id
            if neighbor_id in settled:
                continue
            weight = edge.weight(weight_type)
            candidate = current_dist + weight
            if candidate < distances[neighbor_id]:
                distances[neighbor_id] = candidate
                predecessors[neighbor_id] = current_id
                pq.push(neighbor_id, candidate)

    elapsed_ms = (time.perf_counter() - started) * 1000.0

    if distances[destination_id] is math.inf or math.isinf(distances[destination_id]):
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
        total_weight=distances[destination_id],
        weight_type=weight_type,
        total_distance_km=totals["total_distance_km"],
        total_travel_time_minutes=totals["total_travel_time_minutes"],
        total_cost=totals["total_cost"],
        nodes_explored=nodes_explored,
        execution_time_ms=round(elapsed_ms, 4),
        exploration_order=exploration_order,
        metadata={
            "weight_type": weight_type.value,
            "settled_nodes": len(settled),
        },
    )


def reconstruct_path(
    predecessors: dict[str, str | None],
    start_id: str,
    destination_id: str,
) -> list[str]:
    """Walk predecessor pointers from destination back to start.

    Independently testable. Raises ``NotFoundError`` if the chain is broken
    (should not happen after a successful Dijkstra run).
    """
    if destination_id not in predecessors:
        raise NotFoundError(
            f"Destination '{destination_id}' has no predecessor entry.",
            details={"destination_id": destination_id},
        )

    path: list[str] = []
    current: str | None = destination_id
    seen: set[str] = set()

    while current is not None:
        if current in seen:
            raise ValidationAppError(
                "Cycle detected while reconstructing shortest path.",
                details={"node_id": current},
            )
        seen.add(current)
        path.append(current)
        if current == start_id:
            break
        current = predecessors.get(current)

    if not path or path[-1] != start_id:
        raise NotFoundError(
            "Could not reconstruct path back to the start node.",
            details={"start_id": start_id, "destination_id": destination_id},
        )

    path.reverse()
    return path
