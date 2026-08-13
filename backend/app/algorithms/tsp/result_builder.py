"""Helpers to assemble MultiStopRoute results from a place sequence."""

from __future__ import annotations

import math
from collections.abc import Mapping, Sequence

from app.algorithms.graph.types import WeightType
from app.algorithms.tsp.matrix_utils import compute_route_totals, route_has_missing_edges
from app.algorithms.tsp.problem import MultiStopProblem
from app.domain.multi_stop import (
    ConstructionStep,
    MultiStopRoute,
    OptimizationHistoryEntry,
    TourType,
)
from app.domain.route import RouteMatrix


def infeasible_route(
    *,
    problem: MultiStopProblem,
    algorithm: str,
    reason: str,
    execution_time_ms: float,
    names: Mapping[str, str] | None = None,
    selection_reason: str | None = None,
) -> MultiStopRoute:
    names = names or {}
    return MultiStopRoute(
        feasible=False,
        algorithm=algorithm,
        optimal=algorithm == "DP_BITMASK",
        tour_type=problem.tour_type,
        weight_type=problem.weight_type.value,
        origin_id=problem.origin_id,
        origin_name=names.get(problem.origin_id, problem.origin_id),
        destination_id=problem.destination_id,
        destination_name=(
            names.get(problem.destination_id, problem.destination_id)
            if problem.destination_id
            else None
        ),
        route=(),
        route_names=(),
        ordered_stops=(),
        total_weight=math.inf,
        total_distance_km=0.0,
        total_travel_time_minutes=0.0,
        total_cost=0.0,
        number_of_stops=0,
        execution_time_ms=round(execution_time_ms, 4),
        reason=reason,
        message=reason,
        selection_reason=selection_reason,
    )


def build_route_result(
    *,
    problem: MultiStopProblem,
    algorithm: str,
    optimal: bool,
    route: Sequence[str],
    matrix: RouteMatrix,
    execution_time_ms: float,
    names: Mapping[str, str] | None = None,
    optimality_verified: bool = False,
    selection_reason: str | None = None,
    dp_states: int | None = None,
    iterations: int | None = None,
    initial_cost: float | None = None,
    final_cost: float | None = None,
    improvement_percent: float | None = None,
    improvement_absolute: float | None = None,
    optimization_history: Sequence[OptimizationHistoryEntry] = (),
    construction_steps: Sequence[ConstructionStep] = (),
    message: str | None = None,
    metadata: dict[str, str | int | float | bool] | None = None,
) -> MultiStopRoute:
    names = names or {}
    route_list = list(route)

    if len(route_list) < 1 or route_has_missing_edges(route_list, matrix):
        return infeasible_route(
            problem=problem,
            algorithm=algorithm,
            reason="One or more required stops are unreachable.",
            execution_time_ms=execution_time_ms,
            names=names,
            selection_reason=selection_reason,
        )

    totals = compute_route_totals(route_list, matrix, problem.weight_type)
    if math.isinf(totals["total_weight"]):
        return infeasible_route(
            problem=problem,
            algorithm=algorithm,
            reason="One or more required stops are unreachable.",
            execution_time_ms=execution_time_ms,
            names=names,
            selection_reason=selection_reason,
        )

    # Intermediate stops = route without fixed origin (and without closing return / end).
    ordered = _extract_ordered_stops(route_list, problem)

    return MultiStopRoute(
        feasible=True,
        algorithm=algorithm,
        optimal=optimal,
        optimality_verified=optimality_verified,
        tour_type=problem.tour_type,
        weight_type=problem.weight_type.value,
        origin_id=problem.origin_id,
        origin_name=names.get(problem.origin_id, problem.origin_id),
        destination_id=problem.destination_id,
        destination_name=(
            names.get(problem.destination_id, problem.destination_id)
            if problem.destination_id
            else None
        ),
        route=tuple(route_list),
        route_names=tuple(names.get(pid, pid) for pid in route_list),
        ordered_stops=tuple(ordered),
        total_weight=totals["total_weight"],
        total_distance_km=totals["total_distance_km"],
        total_travel_time_minutes=totals["total_travel_time_minutes"],
        total_cost=totals["total_cost"],
        number_of_stops=len(route_list),
        execution_time_ms=round(execution_time_ms, 4),
        selection_reason=selection_reason,
        dp_states=dp_states,
        iterations=iterations,
        initial_cost=initial_cost,
        final_cost=final_cost if final_cost is not None else totals["total_weight"],
        improvement_percent=improvement_percent,
        improvement_absolute=improvement_absolute,
        optimization_history=tuple(optimization_history),
        construction_steps=tuple(construction_steps),
        message=message,
        metadata=metadata or {},
    )


def _extract_ordered_stops(route: list[str], problem: MultiStopProblem) -> list[str]:
    if not route:
        return []
    body = list(route[1:])
    if problem.tour_type is TourType.CLOSED:
        if body and body[-1] == problem.origin_id:
            body = body[:-1]
    elif problem.destination_id and body and body[-1] == problem.destination_id:
        body = body[:-1]
    return body


def trivial_route_for_empty_stops(
    problem: MultiStopProblem,
    matrix: RouteMatrix,
    *,
    algorithm: str,
    optimal: bool,
    execution_time_ms: float,
    names: Mapping[str, str] | None = None,
    selection_reason: str | None = None,
    dp_states: int | None = None,
) -> MultiStopRoute:
    """N=0: origin only, or origin→destination, or origin→origin (closed)."""
    if problem.tour_type is TourType.CLOSED:
        route = [problem.origin_id]
    elif problem.destination_id and problem.destination_id != problem.origin_id:
        route = [problem.origin_id, problem.destination_id]
    else:
        route = [problem.origin_id]

    return build_route_result(
        problem=problem,
        algorithm=algorithm,
        optimal=optimal,
        route=route,
        matrix=matrix,
        execution_time_ms=execution_time_ms,
        names=names,
        selection_reason=selection_reason,
        dp_states=dp_states,
        message="No intermediate stops to order.",
    )


def validate_route_invariants(
    route: Sequence[str],
    problem: MultiStopProblem,
) -> None:
    """Ensure start/end fixed and each required stop appears exactly once."""
    from app.core.exceptions import ValidationAppError

    if not route:
        raise ValidationAppError("Route is empty after optimization.")
    if route[0] != problem.origin_id:
        raise ValidationAppError(
            "Optimized route must start at the origin.",
            details={"expected": problem.origin_id, "actual": route[0]},
        )

    required = set(problem.stop_ids)
    if problem.tour_type is TourType.CLOSED:
        if route[-1] != problem.origin_id:
            raise ValidationAppError(
                "Closed tour must return to the origin.",
                details={"origin": problem.origin_id, "end": route[-1]},
            )
        middle = list(route[1:-1]) if len(route) > 1 else []
    else:
        if problem.destination_id:
            if route[-1] != problem.destination_id:
                raise ValidationAppError(
                    "Open tour must end at the destination.",
                    details={
                        "expected": problem.destination_id,
                        "actual": route[-1],
                    },
                )
            middle = list(route[1:-1])
        else:
            middle = list(route[1:])

    if sorted(middle) != sorted(required):
        raise ValidationAppError(
            "Optimized route must contain each required stop exactly once.",
            details={
                "expected_stops": sorted(required),
                "actual_middle": sorted(middle),
            },
        )


# Re-export WeightType for callers that import from this module.
__all__ = [
    "WeightType",
    "build_route_result",
    "infeasible_route",
    "trivial_route_for_empty_stops",
    "validate_route_invariants",
]
