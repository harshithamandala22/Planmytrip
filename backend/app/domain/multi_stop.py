"""Multi-stop route domain model.

Phase 3/4 answer "how do I get from A to B?" (shortest path).
Phase 5 answers "in what order should I visit A, B, C, D?" (tour ordering).

These concepts stay separate: a multi-stop route is an ordered place sequence
plus aggregate metrics derived from the route matrix — not a single Dijkstra path.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from enum import StrEnum


class TourType(StrEnum):
    """Whether the tour returns to the start."""

    OPEN = "OPEN"
    CLOSED = "CLOSED"


class MultiStopAlgorithmName(StrEnum):
    AUTO = "AUTO"
    DP_BITMASK = "DP_BITMASK"
    NEAREST_NEIGHBOR = "NEAREST_NEIGHBOR"
    NEAREST_NEIGHBOR_2OPT = "NEAREST_NEIGHBOR_2OPT"


@dataclass(frozen=True, slots=True)
class OptimizationHistoryEntry:
    iteration: int
    cost: float


@dataclass(frozen=True, slots=True)
class ConstructionStep:
    """One greedy construction decision (Nearest Neighbor playground trace)."""

    step: int
    current_place_id: str
    current_place_name: str
    chosen_place_id: str | None
    chosen_place_name: str | None
    edge_cost: float | None
    remaining_count: int


@dataclass(frozen=True, slots=True)
class MultiStopRoute:
    """Normalized multi-stop route result returned by TSP / heuristics."""

    feasible: bool
    algorithm: str
    optimal: bool
    tour_type: TourType
    weight_type: str
    origin_id: str
    origin_name: str
    destination_id: str | None
    destination_name: str | None
    # Full ordered place ids: start → … → end (end == start for CLOSED).
    route: tuple[str, ...]
    route_names: tuple[str, ...]
    # Intermediate required stops in visit order (excludes fixed origin/end).
    ordered_stops: tuple[str, ...]
    total_weight: float
    total_distance_km: float
    total_travel_time_minutes: float
    total_cost: float
    number_of_stops: int
    execution_time_ms: float
    optimality_verified: bool = False
    selection_reason: str | None = None
    dp_states: int | None = None
    iterations: int | None = None
    initial_cost: float | None = None
    final_cost: float | None = None
    improvement_percent: float | None = None
    improvement_absolute: float | None = None
    optimization_history: tuple[OptimizationHistoryEntry, ...] = ()
    construction_steps: tuple[ConstructionStep, ...] = ()
    reason: str | None = None
    message: str | None = None
    metadata: dict[str, str | int | float | bool] = field(default_factory=dict)
