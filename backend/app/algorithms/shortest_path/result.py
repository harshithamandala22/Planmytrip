"""Structured shortest-path result returned by Dijkstra / A*."""

from __future__ import annotations

from dataclasses import dataclass, field

from app.algorithms.graph.types import WeightType


@dataclass(frozen=True, slots=True)
class ShortestPathResult:
    """Outcome of a single-source / single-target shortest-path run.

    Metrics (`nodes_explored`, `execution_time_ms`, `exploration_order`) are
    measured from the actual algorithm execution -- never fabricated.
    """

    algorithm: str
    found: bool
    path: list[str]
    path_names: list[str]
    total_weight: float
    weight_type: WeightType
    total_distance_km: float
    total_travel_time_minutes: float
    total_cost: float
    nodes_explored: int
    execution_time_ms: float
    message: str | None = None
    exploration_order: list[str] = field(default_factory=list)
    metadata: dict[str, str | int | float | bool] = field(default_factory=dict)
