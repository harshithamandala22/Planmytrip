"""Nearest Neighbor greedy multi-stop heuristic.

From the current location, repeatedly choose the cheapest unvisited required
stop under the selected weight. Deterministic: ties break by place id order.

Complexity:
    Time:  O(N²)
    Space: O(N)

Marked ``optimal=false`` — optimality is never claimed without an exact check.
"""

from __future__ import annotations

import math
import time
from collections.abc import Mapping
from typing import Final

from app.algorithms.tsp.matrix_utils import leg_weight
from app.algorithms.tsp.problem import MultiStopProblem
from app.algorithms.tsp.result_builder import (
    build_route_result,
    infeasible_route,
    trivial_route_for_empty_stops,
)
from app.domain.multi_stop import (
    ConstructionStep,
    MultiStopAlgorithmName,
    MultiStopRoute,
    TourType,
)
from app.domain.route import RouteMatrix

ALGORITHM_NAME: Final[str] = MultiStopAlgorithmName.NEAREST_NEIGHBOR.value


def solve_nearest_neighbor(
    problem: MultiStopProblem,
    matrix: RouteMatrix,
    *,
    names: Mapping[str, str] | None = None,
    selection_reason: str | None = None,
) -> MultiStopRoute:
    started = time.perf_counter()
    names = names or {}
    stops = list(problem.stop_ids)
    n = len(stops)

    if n == 0:
        elapsed = (time.perf_counter() - started) * 1000.0
        return trivial_route_for_empty_stops(
            problem,
            matrix,
            algorithm=ALGORITHM_NAME,
            optimal=False,
            execution_time_ms=elapsed,
            names=names,
            selection_reason=selection_reason,
        )

    remaining = set(stops)
    route = [problem.origin_id]
    current = problem.origin_id
    steps: list[ConstructionStep] = []
    step_i = 0

    while remaining:
        best_stop: str | None = None
        best_cost = math.inf
        # Deterministic tie-break: sorted place ids.
        for stop in sorted(remaining):
            c = leg_weight(matrix, current, stop, problem.weight_type)
            if c < best_cost:
                best_cost = c
                best_stop = stop
        if best_stop is None or math.isinf(best_cost):
            elapsed = (time.perf_counter() - started) * 1000.0
            return infeasible_route(
                problem=problem,
                algorithm=ALGORITHM_NAME,
                reason="One or more required stops are unreachable.",
                execution_time_ms=elapsed,
                names=names,
                selection_reason=selection_reason,
            )
        step_i += 1
        steps.append(
            ConstructionStep(
                step=step_i,
                current_place_id=current,
                current_place_name=names.get(current, current),
                chosen_place_id=best_stop,
                chosen_place_name=names.get(best_stop, best_stop),
                edge_cost=round(best_cost, 4),
                remaining_count=len(remaining),
            )
        )
        route.append(best_stop)
        remaining.remove(best_stop)
        current = best_stop

    if problem.tour_type is TourType.CLOSED:
        close = leg_weight(matrix, current, problem.origin_id, problem.weight_type)
        if math.isinf(close):
            elapsed = (time.perf_counter() - started) * 1000.0
            return infeasible_route(
                problem=problem,
                algorithm=ALGORITHM_NAME,
                reason="Cannot return to origin — closing edge is unreachable.",
                execution_time_ms=elapsed,
                names=names,
                selection_reason=selection_reason,
            )
        step_i += 1
        steps.append(
            ConstructionStep(
                step=step_i,
                current_place_id=current,
                current_place_name=names.get(current, current),
                chosen_place_id=problem.origin_id,
                chosen_place_name=names.get(problem.origin_id, problem.origin_id),
                edge_cost=round(close, 4),
                remaining_count=0,
            )
        )
        route.append(problem.origin_id)
    elif problem.destination_id is not None:
        close = leg_weight(
            matrix, current, problem.destination_id, problem.weight_type
        )
        if math.isinf(close):
            elapsed = (time.perf_counter() - started) * 1000.0
            return infeasible_route(
                problem=problem,
                algorithm=ALGORITHM_NAME,
                reason="Cannot reach destination from the last stop.",
                execution_time_ms=elapsed,
                names=names,
                selection_reason=selection_reason,
            )
        step_i += 1
        steps.append(
            ConstructionStep(
                step=step_i,
                current_place_id=current,
                current_place_name=names.get(current, current),
                chosen_place_id=problem.destination_id,
                chosen_place_name=names.get(
                    problem.destination_id, problem.destination_id
                ),
                edge_cost=round(close, 4),
                remaining_count=0,
            )
        )
        route.append(problem.destination_id)

    elapsed = (time.perf_counter() - started) * 1000.0
    return build_route_result(
        problem=problem,
        algorithm=ALGORITHM_NAME,
        optimal=False,
        route=route,
        matrix=matrix,
        execution_time_ms=elapsed,
        names=names,
        selection_reason=selection_reason,
        construction_steps=steps,
    )
