"""Adjacency-list weighted graph.

Independently unit-testable. Used by Dijkstra (Phase 3), A* (Phase 4), and
TSP / heuristics (Phase 5) without any knowledge of Places providers.
"""

from __future__ import annotations

from collections.abc import Iterable, Iterator

from app.algorithms.graph.edge import GraphEdge
from app.algorithms.graph.node import GraphNode
from app.algorithms.graph.types import GraphDirection, TravelMode, WeightType
from app.core.exceptions import NotFoundError, ValidationAppError


class WeightedGraph:
    """Mutable weighted graph with adjacency-list storage.

    For ``UNDIRECTED`` graphs, ``add_edge`` inserts both A→B and B→A using
    the same weights (suitable for demo haversine matrices). Callers that
    already know asymmetric times should use ``DIRECTED`` and add each
    direction explicitly.
    """

    def __init__(self, *, direction: GraphDirection = GraphDirection.UNDIRECTED) -> None:
        self._direction = direction
        self._nodes: dict[str, GraphNode] = {}
        # adjacency: source_id -> destination_id -> GraphEdge
        self._adjacency: dict[str, dict[str, GraphEdge]] = {}

    @property
    def direction(self) -> GraphDirection:
        return self._direction

    @property
    def is_directed(self) -> bool:
        return self._direction is GraphDirection.DIRECTED

    def node_count(self) -> int:
        return len(self._nodes)

    def edge_count(self) -> int:
        """Number of directed edges stored in the adjacency list."""
        return sum(len(neighbors) for neighbors in self._adjacency.values())

    def nodes(self) -> Iterator[GraphNode]:
        return iter(self._nodes.values())

    def edges(self) -> Iterator[GraphEdge]:
        for neighbors in self._adjacency.values():
            yield from neighbors.values()

    def has_node(self, node_id: str) -> bool:
        return node_id in self._nodes

    def get_node(self, node_id: str) -> GraphNode:
        try:
            return self._nodes[node_id]
        except KeyError as exc:
            raise NotFoundError(
                f"Graph node '{node_id}' does not exist.",
                details={"node_id": node_id},
            ) from exc

    def add_node(self, node: GraphNode) -> None:
        if node.id in self._nodes:
            existing = self._nodes[node.id]
            if existing != node:
                raise ValidationAppError(
                    f"Node '{node.id}' already exists with different attributes.",
                    details={"node_id": node.id},
                )
            return
        self._nodes[node.id] = node
        self._adjacency.setdefault(node.id, {})

    def add_nodes(self, nodes: Iterable[GraphNode]) -> None:
        for node in nodes:
            self.add_node(node)

    def add_edge(
        self,
        source_id: str,
        destination_id: str,
        *,
        distance_km: float,
        travel_time_minutes: float,
        cost: float = 0.0,
        travel_mode: TravelMode = TravelMode.DRIVING,
    ) -> None:
        if source_id not in self._nodes:
            raise NotFoundError(
                f"Cannot add edge: source node '{source_id}' is missing.",
                details={"source_id": source_id},
            )
        if destination_id not in self._nodes:
            raise NotFoundError(
                f"Cannot add edge: destination node '{destination_id}' is missing.",
                details={"destination_id": destination_id},
            )
        if source_id == destination_id:
            raise ValidationAppError(
                "Self-loop edges are not supported.",
                details={"node_id": source_id},
            )

        edge = GraphEdge(
            source_id=source_id,
            destination_id=destination_id,
            distance_km=distance_km,
            travel_time_minutes=travel_time_minutes,
            cost=cost,
            travel_mode=travel_mode,
        )
        self._adjacency[source_id][destination_id] = edge

        if self._direction is GraphDirection.UNDIRECTED:
            reverse = GraphEdge(
                source_id=destination_id,
                destination_id=source_id,
                distance_km=distance_km,
                travel_time_minutes=travel_time_minutes,
                cost=cost,
                travel_mode=travel_mode,
            )
            self._adjacency[destination_id][source_id] = reverse

    def get_edge(self, source_id: str, destination_id: str) -> GraphEdge | None:
        return self._adjacency.get(source_id, {}).get(destination_id)

    def neighbors(self, node_id: str) -> Iterator[GraphEdge]:
        if node_id not in self._nodes:
            raise NotFoundError(
                f"Graph node '{node_id}' does not exist.",
                details={"node_id": node_id},
            )
        yield from self._adjacency.get(node_id, {}).values()

    def metadata(self) -> dict[str, int | bool | str]:
        return {
            "nodes": self.node_count(),
            "edges": self.edge_count(),
            "directed": self.is_directed,
            "direction": self._direction.value,
        }

    def path_totals(
        self,
        path: list[str],
    ) -> dict[str, float]:
        """Sum distance / time / cost along an existing node-id path."""
        total_distance = 0.0
        total_time = 0.0
        total_cost = 0.0
        for i in range(len(path) - 1):
            edge = self.get_edge(path[i], path[i + 1])
            if edge is None:
                raise NotFoundError(
                    f"No edge between '{path[i]}' and '{path[i + 1]}'.",
                    details={"source_id": path[i], "destination_id": path[i + 1]},
                )
            total_distance += edge.weight(WeightType.DISTANCE)
            total_time += edge.weight(WeightType.TRAVEL_TIME)
            total_cost += edge.weight(WeightType.COST)
        return {
            "total_distance_km": total_distance,
            "total_travel_time_minutes": total_time,
            "total_cost": total_cost,
        }
