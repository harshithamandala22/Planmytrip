"""Shortest-path algorithm strategy abstraction.

Lets the application service choose Dijkstra or A* without duplicating
graph-building / orchestration logic.
"""

from __future__ import annotations

from enum import StrEnum
from typing import Protocol

from app.algorithms.graph.graph import WeightedGraph
from app.algorithms.graph.types import WeightType
from app.algorithms.shortest_path.astar import ALGORITHM_NAME as ASTAR_NAME
from app.algorithms.shortest_path.astar import astar
from app.algorithms.shortest_path.dijkstra import ALGORITHM_NAME as DIJKSTRA_NAME
from app.algorithms.shortest_path.dijkstra import dijkstra
from app.algorithms.shortest_path.result import ShortestPathResult
from app.core.exceptions import ValidationAppError


class ShortestPathAlgorithmName(StrEnum):
    DIJKSTRA = "DIJKSTRA"
    ASTAR = "ASTAR"


class ShortestPathAlgorithm(Protocol):
    """Strategy interface for single-pair shortest-path solvers."""

    @property
    def name(self) -> str:
        ...

    def find_path(
        self,
        graph: WeightedGraph,
        start_id: str,
        destination_id: str,
        *,
        weight_type: WeightType,
    ) -> ShortestPathResult:
        ...


class DijkstraAlgorithm:
    @property
    def name(self) -> str:
        return DIJKSTRA_NAME

    def find_path(
        self,
        graph: WeightedGraph,
        start_id: str,
        destination_id: str,
        *,
        weight_type: WeightType,
    ) -> ShortestPathResult:
        return dijkstra(graph, start_id, destination_id, weight_type=weight_type)


class AStarAlgorithm:
    def __init__(self, *, max_speed_kmh: float = 120.0) -> None:
        self._max_speed_kmh = max_speed_kmh

    @property
    def name(self) -> str:
        return ASTAR_NAME

    def find_path(
        self,
        graph: WeightedGraph,
        start_id: str,
        destination_id: str,
        *,
        weight_type: WeightType,
    ) -> ShortestPathResult:
        return astar(
            graph,
            start_id,
            destination_id,
            weight_type=weight_type,
            max_speed_kmh=self._max_speed_kmh,
        )


def get_shortest_path_algorithm(
    name: ShortestPathAlgorithmName | str,
    *,
    max_speed_kmh: float = 120.0,
) -> ShortestPathAlgorithm:
    normalized = ShortestPathAlgorithmName(str(name).upper())
    if normalized is ShortestPathAlgorithmName.DIJKSTRA:
        return DijkstraAlgorithm()
    if normalized is ShortestPathAlgorithmName.ASTAR:
        return AStarAlgorithm(max_speed_kmh=max_speed_kmh)
    raise ValidationAppError(
        f"Unsupported shortest-path algorithm: {name}",
        details={"algorithm": str(name)},
    )
