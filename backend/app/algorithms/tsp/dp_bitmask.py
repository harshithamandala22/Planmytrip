"""Exact TSP via iterative Dynamic Programming + Bitmask (Held–Karp style).

State:
    dp[mask][i] = minimum cost to visit the subset ``mask`` of intermediate
    stops and end at stop ``i``.

Complexity:
    Time:  O(N² · 2^N)
    Space: O(N · 2^N)

Supports asymmetric (directed) cost matrices and both OPEN and CLOSED tours.
Parent pointers recover the optimal visit order — cost alone is not enough.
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
from app.domain.multi_stop import MultiStopAlgorithmName, MultiStopRoute, TourType
from app.domain.route import RouteMatrix

ALGORITHM_NAME: Final[str] = MultiStopAlgorithmName.DP_BITMASK.value


def solve_tsp_dp_bitmask(
    problem: MultiStopProblem,
    matrix: RouteMatrix,
    *,
    names: Mapping[str, str] | None = None,
    selection_reason: str | None = None,
) -> MultiStopRoute:
    """Compute a provably optimal multi-stop route for the given problem."""
    started = time.perf_counter()
    stops = list(problem.stop_ids)
    n = len(stops)

    if n == 0:
        elapsed = (time.perf_counter() - started) * 1000.0
        return trivial_route_for_empty_stops(
            problem,
            matrix,
            algorithm=ALGORITHM_NAME,
            optimal=True,
            execution_time_ms=elapsed,
            names=names,
            selection_reason=selection_reason,
            dp_states=0,
        )

    def cost(a: str, b: str) -> float:
        return leg_weight(matrix, a, b, problem.weight_type)

    # dp[mask][i], parent[mask][i] → previous stop index (or -1 from origin)
    size = 1 << n
    dp: list[list[float]] = [[math.inf] * n for _ in range(size)]
    parent: list[list[int]] = [[-1] * n for _ in range(size)]
    states_filled = 0

    for i, stop in enumerate(stops):
        c = cost(problem.origin_id, stop)
        if not math.isinf(c):
            dp[1 << i][i] = c
            parent[1 << i][i] = -1
            states_filled += 1

    for mask in range(size):
        for i in range(n):
            if not (mask & (1 << i)):
                continue
            current = dp[mask][i]
            if math.isinf(current):
                continue
            for j in range(n):
                if mask & (1 << j):
                    continue
                edge = cost(stops[i], stops[j])
                if math.isinf(edge):
                    continue
                new_mask = mask | (1 << j)
                candidate = current + edge
                if candidate < dp[new_mask][j]:
                    if math.isinf(dp[new_mask][j]):
                        states_filled += 1
                    dp[new_mask][j] = candidate
                    parent[new_mask][j] = i

    full = size - 1
    best = math.inf
    best_end = -1

    open_without_fixed_end = (
        problem.tour_type is TourType.OPEN and problem.destination_id is None
    )

    for i in range(n):
        if math.isinf(dp[full][i]):
            continue
        if open_without_fixed_end:
            candidate = dp[full][i]
        else:
            end_id = (
                problem.origin_id
                if problem.tour_type is TourType.CLOSED
                else problem.destination_id
            )
            assert end_id is not None
            tail = cost(stops[i], end_id)
            if math.isinf(tail):
                continue
            candidate = dp[full][i] + tail
        if candidate < best:
            best = candidate
            best_end = i

    elapsed = (time.perf_counter() - started) * 1000.0

    if best_end < 0 or math.isinf(best):
        return infeasible_route(
            problem=problem,
            algorithm=ALGORITHM_NAME,
            reason="One or more required stops are unreachable.",
            execution_time_ms=elapsed,
            names=names,
            selection_reason=selection_reason,
        )

    # Reconstruct intermediate order via parent pointers.
    order_indices: list[int] = []
    mask = full
    cur = best_end
    while cur != -1:
        order_indices.append(cur)
        prev = parent[mask][cur]
        if prev == -1:
            break
        mask ^= 1 << cur
        cur = prev
    order_indices.reverse()

    if len(order_indices) != n:
        return infeasible_route(
            problem=problem,
            algorithm=ALGORITHM_NAME,
            reason="Failed to reconstruct an optimal tour (broken parent chain).",
            execution_time_ms=elapsed,
            names=names,
            selection_reason=selection_reason,
        )

    route = [problem.origin_id, *[stops[i] for i in order_indices]]
    if problem.tour_type is TourType.CLOSED:
        route.append(problem.origin_id)
    elif problem.destination_id is not None:
        route.append(problem.destination_id)

    return build_route_result(
        problem=problem,
        algorithm=ALGORITHM_NAME,
        optimal=True,
        route=route,
        matrix=matrix,
        execution_time_ms=elapsed,
        names=names,
        selection_reason=selection_reason,
        dp_states=states_filled,
        final_cost=best,
        metadata={
            "table_cells": n * size,
            "states_filled": states_filled,
            "n": n,
        },
    )
