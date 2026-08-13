from __future__ import annotations

import math

import pytest

from app.algorithms.constants import FLOAT_TOLERANCE
from app.algorithms.graph.types import WeightType
from app.algorithms.tsp.dp_bitmask import solve_tsp_dp_bitmask
from app.algorithms.tsp.problem import normalize_multi_stop_problem
from app.domain.multi_stop import TourType
from tests.unit.tsp_fixtures import (
    closed_problem,
    known_asymmetric_matrix,
    matrix_from_weights,
    open_problem,
)


def test_n0_open_origin_to_destination() -> None:
    matrix = known_asymmetric_matrix()
    problem = open_problem(stops=[])
    result = solve_tsp_dp_bitmask(problem, matrix)
    assert result.feasible is True
    assert result.optimal is True
    assert result.route == ("S", "T")
    assert result.total_weight == pytest.approx(50.0, abs=FLOAT_TOLERANCE)


def test_n0_closed_origin_only() -> None:
    matrix = known_asymmetric_matrix()
    problem = closed_problem(stops=[])
    result = solve_tsp_dp_bitmask(problem, matrix)
    assert result.feasible is True
    assert result.route == ("S",)
    assert result.total_weight == pytest.approx(0.0, abs=FLOAT_TOLERANCE)


def test_n1_open() -> None:
    matrix = known_asymmetric_matrix()
    problem = open_problem(stops=["A"])
    result = solve_tsp_dp_bitmask(problem, matrix)
    assert result.route == ("S", "A", "T")
    assert result.total_weight == pytest.approx(6.0, abs=FLOAT_TOLERANCE)


def test_n2_known_optimal_open() -> None:
    matrix = known_asymmetric_matrix()
    problem = open_problem(stops=["A", "B"])
    result = solve_tsp_dp_bitmask(problem, matrix)
    assert result.feasible is True
    assert result.optimal is True
    assert result.route == ("S", "A", "B", "T")
    assert result.total_weight == pytest.approx(6.0, abs=FLOAT_TOLERANCE)
    assert result.dp_states is not None and result.dp_states > 0


def test_asymmetric_matrix_not_assuming_symmetry() -> None:
    """If the algorithm assumed symmetry it would mis-cost B→A vs A→B."""
    matrix = known_asymmetric_matrix()
    problem = open_problem(stops=["A", "B"])
    result = solve_tsp_dp_bitmask(problem, matrix)
    # Optimal uses A→B (2), not B→A (4)
    assert result.route == ("S", "A", "B", "T")


def test_closed_tsp_returns_to_start() -> None:
    matrix = matrix_from_weights(
        ["S", "A", "B"],
        {
            ("S", "A"): (1.0, 1.0, 1.0),
            ("A", "B"): (1.0, 1.0, 1.0),
            ("B", "S"): (1.0, 1.0, 1.0),
            ("S", "B"): (5.0, 5.0, 5.0),
            ("B", "A"): (5.0, 5.0, 5.0),
            ("A", "S"): (5.0, 5.0, 5.0),
        },
    )
    problem = closed_problem(stops=["A", "B"])
    result = solve_tsp_dp_bitmask(problem, matrix)
    assert result.feasible is True
    assert result.route[0] == "S"
    assert result.route[-1] == "S"
    assert set(result.route[1:-1]) == {"A", "B"}
    assert result.total_weight == pytest.approx(3.0, abs=FLOAT_TOLERANCE)


def test_unreachable_edge_infeasible() -> None:
    matrix = matrix_from_weights(
        ["S", "A", "T"],
        {
            ("S", "A"): (1.0, 1.0, 1.0),
            # missing A→T
        },
    )
    problem = open_problem(stops=["A"])
    result = solve_tsp_dp_bitmask(problem, matrix)
    assert result.feasible is False
    assert "unreachable" in (result.reason or "").lower()


def test_duplicate_stops_removed() -> None:
    problem = normalize_multi_stop_problem(
        origin_id="S",
        stop_ids=["A", "A", "B"],
        destination_id="T",
        tour_type=TourType.OPEN,
        weight_type=WeightType.DISTANCE,
    )
    assert problem.stop_ids == ("A", "B")


def test_start_included_in_stops_removed() -> None:
    problem = normalize_multi_stop_problem(
        origin_id="S",
        stop_ids=["S", "A", "B"],
        destination_id="T",
        tour_type=TourType.OPEN,
        weight_type=WeightType.DISTANCE,
    )
    assert "S" not in problem.stop_ids


def test_destination_included_in_stops_removed() -> None:
    problem = normalize_multi_stop_problem(
        origin_id="S",
        stop_ids=["A", "T", "B"],
        destination_id="T",
        tour_type=TourType.OPEN,
        weight_type=WeightType.DISTANCE,
    )
    assert "T" not in problem.stop_ids


def test_multiple_optimal_routes_same_cost() -> None:
    matrix = matrix_from_weights(
        ["S", "A", "B", "T"],
        {
            ("S", "A"): (1.0, 1.0, 1.0),
            ("S", "B"): (1.0, 1.0, 1.0),
            ("A", "B"): (1.0, 1.0, 1.0),
            ("B", "A"): (1.0, 1.0, 1.0),
            ("A", "T"): (1.0, 1.0, 1.0),
            ("B", "T"): (1.0, 1.0, 1.0),
        },
    )
    problem = open_problem(stops=["A", "B"])
    result = solve_tsp_dp_bitmask(problem, matrix)
    assert result.feasible is True
    assert result.total_weight == pytest.approx(3.0, abs=FLOAT_TOLERANCE)


def test_weight_types_change_objective() -> None:
    matrix = matrix_from_weights(
        ["S", "A", "B", "T"],
        {
            ("S", "A"): (1.0, 100.0, 1.0),
            ("S", "B"): (100.0, 1.0, 1.0),
            ("A", "B"): (1.0, 1.0, 1.0),
            ("B", "A"): (1.0, 1.0, 1.0),
            ("A", "T"): (1.0, 1.0, 1.0),
            ("B", "T"): (1.0, 1.0, 1.0),
        },
    )
    by_distance = solve_tsp_dp_bitmask(
        open_problem(stops=["A", "B"], weight=WeightType.DISTANCE), matrix
    )
    by_time = solve_tsp_dp_bitmask(
        open_problem(stops=["A", "B"], weight=WeightType.TRAVEL_TIME), matrix
    )
    assert by_distance.route[1] == "A"
    assert by_time.route[1] == "B"


def test_infeasible_does_not_use_inf_as_finite() -> None:
    matrix = matrix_from_weights(["S", "A", "B", "T"], {})
    result = solve_tsp_dp_bitmask(open_problem(stops=["A", "B"]), matrix)
    assert result.feasible is False
    assert math.isinf(result.total_weight)
