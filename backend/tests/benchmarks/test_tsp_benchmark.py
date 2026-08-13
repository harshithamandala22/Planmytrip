"""Optional multi-stop performance benchmarks (excluded from default CI)."""

from __future__ import annotations

import time

import pytest

from app.algorithms.graph.types import WeightType
from app.algorithms.heuristics.nearest_neighbor import solve_nearest_neighbor
from app.algorithms.heuristics.two_opt import improve_with_two_opt
from app.algorithms.tsp.dp_bitmask import solve_tsp_dp_bitmask
from app.algorithms.tsp.problem import normalize_multi_stop_problem
from app.domain.enums import TravelMode
from app.domain.multi_stop import TourType
from app.domain.route import RouteLeg, RouteMatrix


def _complete_matrix(n: int) -> tuple[RouteMatrix, list[str]]:
    ids = [f"p{i}" for i in range(n)]
    legs: list[RouteLeg] = []
    for i, a in enumerate(ids):
        for j, b in enumerate(ids):
            if i == j:
                continue
            dist = float(abs(i - j) + 1)
            legs.append(
                RouteLeg(
                    origin_place_id=a,
                    destination_place_id=b,
                    distance_km=dist,
                    travel_time_minutes=dist * 2,
                    cost=dist * 3,
                    travel_mode=TravelMode.DRIVING,
                )
            )
    return RouteMatrix(legs=tuple(legs), place_ids=tuple(ids)), ids


@pytest.mark.benchmark
@pytest.mark.parametrize("n_stops", [4, 6, 8, 10, 12])
def test_dp_runtime_scales(n_stops: int) -> None:
    # origin + stops + destination
    matrix, ids = _complete_matrix(n_stops + 2)
    origin, *stops, destination = ids
    problem = normalize_multi_stop_problem(
        origin_id=origin,
        stop_ids=stops,
        destination_id=destination,
        tour_type=TourType.OPEN,
        weight_type=WeightType.DISTANCE,
    )
    started = time.perf_counter()
    result = solve_tsp_dp_bitmask(problem, matrix)
    elapsed_ms = (time.perf_counter() - started) * 1000.0
    assert result.feasible
    assert result.dp_states is not None
    print(
        f"DP n={n_stops} states={result.dp_states} "
        f"time_ms={elapsed_ms:.3f} cost={result.total_weight:.3f}"
    )


@pytest.mark.benchmark
@pytest.mark.parametrize("n_stops", [20, 50, 100])
def test_heuristic_runtime_large_n(n_stops: int) -> None:
    matrix, ids = _complete_matrix(n_stops + 2)
    origin, *stops, destination = ids
    problem = normalize_multi_stop_problem(
        origin_id=origin,
        stop_ids=stops,
        destination_id=destination,
        tour_type=TourType.OPEN,
        weight_type=WeightType.DISTANCE,
    )
    t0 = time.perf_counter()
    nn = solve_nearest_neighbor(problem, matrix)
    nn_ms = (time.perf_counter() - t0) * 1000.0
    assert nn.feasible

    t1 = time.perf_counter()
    improved = improve_with_two_opt(
        problem, matrix, nn.route, max_iterations=100
    )
    two_opt_ms = (time.perf_counter() - t1) * 1000.0
    assert improved.feasible
    print(
        f"Heuristic n={n_stops} nn_ms={nn_ms:.3f} "
        f"two_opt_ms={two_opt_ms:.3f} "
        f"nn_cost={nn.total_weight:.3f} two_opt_cost={improved.total_weight:.3f}"
    )
