from __future__ import annotations

import pytest

from app.algorithms.constants import FLOAT_TOLERANCE
from app.algorithms.graph.types import WeightType
from app.algorithms.heuristics.nearest_neighbor import solve_nearest_neighbor
from app.algorithms.heuristics.two_opt import improve_with_two_opt
from app.algorithms.tsp.base import get_multi_stop_optimizer
from app.algorithms.tsp.dp_bitmask import solve_tsp_dp_bitmask
from app.algorithms.tsp.problem import normalize_multi_stop_problem
from app.domain.multi_stop import MultiStopAlgorithmName, TourType
from app.optimization.strategy.selection import select_multi_stop_algorithm
from tests.unit.tsp_fixtures import known_asymmetric_matrix, open_problem, poor_open_route_matrix


def test_dp_cost_not_worse_than_heuristics() -> None:
    matrix = known_asymmetric_matrix()
    problem = open_problem(stops=["A", "B"])

    dp = solve_tsp_dp_bitmask(problem, matrix)
    nn = solve_nearest_neighbor(problem, matrix)
    nn2 = improve_with_two_opt(
        problem, matrix, nn.route, max_iterations=50, algorithm_name="NEAREST_NEIGHBOR_2OPT"
    )

    assert dp.feasible and nn.feasible and nn2.feasible
    assert dp.total_weight <= nn.total_weight + FLOAT_TOLERANCE
    assert dp.total_weight <= nn2.total_weight + FLOAT_TOLERANCE


def test_dp_not_worse_on_poor_matrix() -> None:
    matrix = poor_open_route_matrix()
    problem = normalize_multi_stop_problem(
        origin_id="S",
        stop_ids=["A", "B", "C"],
        destination_id="T",
        tour_type=TourType.OPEN,
        weight_type=WeightType.DISTANCE,
    )
    dp = solve_tsp_dp_bitmask(problem, matrix)
    nn = solve_nearest_neighbor(problem, matrix)
    nn2 = get_multi_stop_optimizer(
        MultiStopAlgorithmName.NEAREST_NEIGHBOR_2OPT, max_iterations=100
    ).optimize(problem, matrix)

    assert dp.feasible
    assert dp.total_weight <= nn.total_weight + FLOAT_TOLERANCE
    assert dp.total_weight <= nn2.total_weight + FLOAT_TOLERANCE


def test_auto_selects_dp_for_small_n() -> None:
    selection = select_multi_stop_algorithm(
        requested=MultiStopAlgorithmName.AUTO, n=8
    )
    assert selection.algorithm is MultiStopAlgorithmName.DP_BITMASK
    assert "N=8" in selection.selection_reason


def test_auto_selects_heuristic_for_large_n(monkeypatch: pytest.MonkeyPatch) -> None:
    from app.config import Settings

    monkeypatch.setenv("TSP_BITMASK_MAX_N", "3")
    settings = Settings(_env_file=None)
    assert settings.tsp_bitmask_max_n == 3
    selection = select_multi_stop_algorithm(
        requested=MultiStopAlgorithmName.AUTO, n=10, settings=settings
    )
    assert selection.algorithm is MultiStopAlgorithmName.NEAREST_NEIGHBOR_2OPT
    assert "N=10" in selection.selection_reason
