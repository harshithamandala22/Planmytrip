"""2-opt local search for multi-stop routes.

Takes an initial route (typically from Nearest Neighbor), copies it, and
repeatedly reverses internal segments while the objective improves.

Invariants:
- origin remains fixed
- destination / closed return remains fixed
- each required stop appears exactly once
- final_cost <= initial_cost (within FLOAT_TOLERANCE)

Complexity for a straightforward implementation: O(K · N²) where K is the
number of improving passes (capped by ``max_iterations``).

Heuristic — does not guarantee a globally optimal tour.
"""

from __future__ import annotations

import math
import time
from collections.abc import Mapping, Sequence
from typing import Final

from app.algorithms.constants import FLOAT_TOLERANCE
from app.algorithms.tsp.matrix_utils import compute_route_totals, leg_weight
from app.algorithms.tsp.problem import MultiStopProblem
from app.algorithms.tsp.result_builder import (
    build_route_result,
    infeasible_route,
    validate_route_invariants,
)
from app.domain.multi_stop import (
    MultiStopAlgorithmName,
    MultiStopRoute,
    OptimizationHistoryEntry,
    TourType,
)
from app.domain.route import RouteMatrix

ALGORITHM_NAME: Final[str] = MultiStopAlgorithmName.NEAREST_NEIGHBOR_2OPT.value
TWO_OPT_ONLY_NAME: Final[str] = "TWO_OPT"


def improve_with_two_opt(
    problem: MultiStopProblem,
    matrix: RouteMatrix,
    initial_route: Sequence[str],
    *,
    max_iterations: int,
    names: Mapping[str, str] | None = None,
    selection_reason: str | None = None,
    algorithm_name: str = ALGORITHM_NAME,
    base_execution_time_ms: float = 0.0,
) -> MultiStopRoute:
    """Run 2-opt on a copy of ``initial_route``; never mutates the input."""
    started = time.perf_counter()
    route = list(initial_route)

    try:
        validate_route_invariants(route, problem)
    except Exception:
        elapsed = (time.perf_counter() - started) * 1000.0
        return infeasible_route(
            problem=problem,
            algorithm=algorithm_name,
            reason="Initial route violates multi-stop invariants.",
            execution_time_ms=elapsed + base_execution_time_ms,
            names=names,
            selection_reason=selection_reason,
        )

    initial_totals = compute_route_totals(route, matrix, problem.weight_type)
    initial_cost = initial_totals["total_weight"]
    if math.isinf(initial_cost):
        elapsed = (time.perf_counter() - started) * 1000.0
        return infeasible_route(
            problem=problem,
            algorithm=algorithm_name,
            reason="One or more required stops are unreachable.",
            execution_time_ms=elapsed + base_execution_time_ms,
            names=names,
            selection_reason=selection_reason,
        )

    history: list[OptimizationHistoryEntry] = [
        OptimizationHistoryEntry(iteration=0, cost=initial_cost)
    ]

    # Open / closed: keep index 0 fixed. For routes with a fixed end, keep
    # the last index fixed too. Closed tours have return-to-origin as last.
    fixed_end = True
    if problem.tour_type is TourType.OPEN and problem.destination_id is None:
        fixed_end = False

    iterations = 0
    improved = True
    while improved and iterations < max_iterations:
        improved = False
        iterations += 1
        # i, j are indices into the mutable middle segment.
        # Route: [0]=origin, [1..end_idx]=body, [last]=fixed end when applicable.
        last = len(route) - 1
        end_limit = last if fixed_end else last + 1
        # Segment reverse between i and k inclusive; edges (i-1,i) and (k,k+1).
        for i in range(1, end_limit - 1):
            for k in range(i + 1, end_limit):
                if fixed_end and k >= last:
                    continue
                delta = _two_opt_delta(route, i, k, matrix, problem)
                if delta < -FLOAT_TOLERANCE:
                    route[i : k + 1] = reversed(route[i : k + 1])
                    improved = True
                    new_cost = compute_route_totals(
                        route, matrix, problem.weight_type
                    )["total_weight"]
                    history.append(
                        OptimizationHistoryEntry(iteration=len(history), cost=new_cost)
                    )
                    break
            if improved:
                break

    validate_route_invariants(route, problem)
    final_totals = compute_route_totals(route, matrix, problem.weight_type)
    final_cost = final_totals["total_weight"]

    # Invariant: never worsen.
    if final_cost > initial_cost + FLOAT_TOLERANCE:
        route = list(initial_route)
        final_cost = initial_cost

    improvement_absolute = initial_cost - final_cost
    improvement_percent = (
        (improvement_absolute / initial_cost) * 100.0 if initial_cost > 0 else 0.0
    )

    elapsed = (time.perf_counter() - started) * 1000.0
    return build_route_result(
        problem=problem,
        algorithm=algorithm_name,
        optimal=False,
        route=route,
        matrix=matrix,
        execution_time_ms=elapsed + base_execution_time_ms,
        names=names,
        selection_reason=selection_reason,
        iterations=iterations,
        initial_cost=round(initial_cost, 6),
        final_cost=round(final_cost, 6),
        improvement_absolute=round(improvement_absolute, 6),
        improvement_percent=round(improvement_percent, 4),
        optimization_history=tuple(history),
        metadata={"max_iterations": max_iterations, "passes": iterations},
    )


def _two_opt_delta(
    route: list[str],
    i: int,
    k: int,
    matrix: RouteMatrix,
    problem: MultiStopProblem,
) -> float:
    """Cost change from reversing route[i..k]. Negative ⇒ improvement."""
    a = route[i - 1]
    b = route[i]
    c = route[k]
    d = route[k + 1] if k + 1 < len(route) else None

    weight = problem.weight_type
    before = leg_weight(matrix, a, b, weight)
    after_remove_end = 0.0
    if d is not None:
        after_remove_end = leg_weight(matrix, c, d, weight)
    else:
        return 0.0

    new_first = leg_weight(matrix, a, c, weight)
    new_second = leg_weight(matrix, b, d, weight)
    if any(math.isinf(x) for x in (before, after_remove_end, new_first, new_second)):
        return math.inf
    return (new_first + new_second) - (before + after_remove_end)
