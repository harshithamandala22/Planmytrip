"""Route-matrix helpers for multi-stop optimizers.

Algorithms consume only these pure helpers — never HTTP / providers.
"""

from __future__ import annotations

import math

from app.algorithms.graph.types import WeightType
from app.domain.route import RouteMatrix


def leg_weight(
    matrix: RouteMatrix,
    origin_id: str,
    destination_id: str,
    weight_type: WeightType,
) -> float:
    """Return directed edge weight, or ``math.inf`` when the pair is missing."""
    if origin_id == destination_id:
        return 0.0
    leg = matrix.leg(origin_id, destination_id)
    if leg is None:
        return math.inf
    if weight_type is WeightType.DISTANCE:
        return float(leg.distance_km)
    if weight_type is WeightType.TRAVEL_TIME:
        return float(leg.travel_time_minutes)
    return float(leg.cost)


def route_has_missing_edges(
    route: list[str] | tuple[str, ...],
    matrix: RouteMatrix,
) -> bool:
    return any(matrix.leg(route[i], route[i + 1]) is None for i in range(len(route) - 1))


def compute_route_totals(
    route: list[str] | tuple[str, ...],
    matrix: RouteMatrix,
    weight_type: WeightType,
) -> dict[str, float]:
    """Sum distance / time / cost / objective along a place-id sequence."""
    total_distance = 0.0
    total_time = 0.0
    total_cost = 0.0
    total_weight = 0.0

    for i in range(len(route) - 1):
        leg = matrix.leg(route[i], route[i + 1])
        if leg is None:
            return {
                "total_distance_km": math.inf,
                "total_travel_time_minutes": math.inf,
                "total_cost": math.inf,
                "total_weight": math.inf,
            }
        total_distance += leg.distance_km
        total_time += leg.travel_time_minutes
        total_cost += leg.cost
        total_weight += leg_weight(matrix, route[i], route[i + 1], weight_type)

    return {
        "total_distance_km": round(total_distance, 6),
        "total_travel_time_minutes": round(total_time, 6),
        "total_cost": round(total_cost, 6),
        "total_weight": round(total_weight, 6),
    }
