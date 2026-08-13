from __future__ import annotations

import pytest

from app.algorithms.constants import FLOAT_TOLERANCE
from app.algorithms.graph.types import WeightType
from app.algorithms.heuristics.nearest_neighbor import solve_nearest_neighbor
from tests.unit.tsp_fixtures import (
    closed_problem,
    known_asymmetric_matrix,
    matrix_from_weights,
    open_problem,
)


def test_basic_open_route() -> None:
    matrix = known_asymmetric_matrix()
    result = solve_nearest_neighbor(open_problem(stops=["A", "B"]), matrix)
    assert result.feasible is True
    assert result.optimal is False
    assert result.route[0] == "S"
    assert result.route[-1] == "T"
    assert set(result.ordered_stops) == {"A", "B"}


def test_deterministic_behavior() -> None:
    matrix = known_asymmetric_matrix()
    problem = open_problem(stops=["A", "B"])
    a = solve_nearest_neighbor(problem, matrix)
    b = solve_nearest_neighbor(problem, matrix)
    assert a.route == b.route
    assert a.total_weight == pytest.approx(b.total_weight, abs=FLOAT_TOLERANCE)


def test_closed_route() -> None:
    matrix = matrix_from_weights(
        ["S", "A", "B"],
        {
            ("S", "A"): (1.0, 1.0, 1.0),
            ("S", "B"): (3.0, 3.0, 3.0),
            ("A", "B"): (1.0, 1.0, 1.0),
            ("B", "A"): (1.0, 1.0, 1.0),
            ("A", "S"): (1.0, 1.0, 1.0),
            ("B", "S"): (1.0, 1.0, 1.0),
        },
    )
    result = solve_nearest_neighbor(closed_problem(stops=["A", "B"]), matrix)
    assert result.feasible is True
    assert result.route[0] == "S"
    assert result.route[-1] == "S"


def test_different_weights() -> None:
    matrix = matrix_from_weights(
        ["S", "A", "B", "T"],
        {
            ("S", "A"): (1.0, 100.0, 50.0),
            ("S", "B"): (100.0, 1.0, 1.0),
            ("A", "B"): (1.0, 1.0, 1.0),
            ("B", "A"): (1.0, 1.0, 1.0),
            ("A", "T"): (1.0, 1.0, 1.0),
            ("B", "T"): (1.0, 1.0, 1.0),
        },
    )
    by_distance = solve_nearest_neighbor(
        open_problem(stops=["A", "B"], weight=WeightType.DISTANCE), matrix
    )
    by_time = solve_nearest_neighbor(
        open_problem(stops=["A", "B"], weight=WeightType.TRAVEL_TIME), matrix
    )
    assert by_distance.route[1] == "A"
    assert by_time.route[1] == "B"


def test_unreachable_node() -> None:
    matrix = matrix_from_weights(
        ["S", "A", "B", "T"],
        {
            ("S", "A"): (1.0, 1.0, 1.0),
            ("A", "T"): (1.0, 1.0, 1.0),
            # B unreachable from S/A
        },
    )
    result = solve_nearest_neighbor(open_problem(stops=["A", "B"]), matrix)
    assert result.feasible is False
