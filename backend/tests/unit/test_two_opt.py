from __future__ import annotations

from app.algorithms.constants import FLOAT_TOLERANCE
from app.algorithms.heuristics.nearest_neighbor import solve_nearest_neighbor
from app.algorithms.heuristics.two_opt import improve_with_two_opt
from app.algorithms.tsp.problem import normalize_multi_stop_problem
from app.algorithms.tsp.result_builder import validate_route_invariants
from app.domain.multi_stop import TourType
from tests.unit.tsp_fixtures import (
    closed_problem,
    matrix_from_weights,
    open_problem,
    poor_open_route_matrix,
)


def test_never_increases_cost() -> None:
    matrix = poor_open_route_matrix()
    problem = normalize_multi_stop_problem(
        origin_id="S",
        stop_ids=["A", "B", "C"],
        destination_id="T",
        tour_type=TourType.OPEN,
        weight_type=open_problem().weight_type,
    )
    nn = solve_nearest_neighbor(problem, matrix)
    assert nn.feasible
    improved = improve_with_two_opt(
        problem, matrix, nn.route, max_iterations=100
    )
    assert improved.feasible
    assert improved.final_cost is not None
    assert improved.initial_cost is not None
    assert improved.final_cost <= improved.initial_cost + FLOAT_TOLERANCE


def test_preserves_required_nodes_and_endpoints() -> None:
    matrix = poor_open_route_matrix()
    problem = normalize_multi_stop_problem(
        origin_id="S",
        stop_ids=["A", "B", "C"],
        destination_id="T",
        tour_type=TourType.OPEN,
        weight_type=open_problem().weight_type,
    )
    nn = solve_nearest_neighbor(problem, matrix)
    improved = improve_with_two_opt(
        problem, matrix, nn.route, max_iterations=50
    )
    validate_route_invariants(improved.route, problem)
    assert improved.route[0] == "S"
    assert improved.route[-1] == "T"


def test_preserves_closed_structure() -> None:
    matrix = matrix_from_weights(
        ["S", "A", "B", "C"],
        {
            ("S", "A"): (1, 1, 1),
            ("S", "B"): (5, 5, 5),
            ("S", "C"): (5, 5, 5),
            ("A", "B"): (5, 5, 5),
            ("A", "C"): (1, 1, 1),
            ("B", "A"): (1, 1, 1),
            ("B", "C"): (1, 1, 1),
            ("C", "A"): (5, 5, 5),
            ("C", "B"): (5, 5, 5),
            ("A", "S"): (5, 5, 5),
            ("B", "S"): (1, 1, 1),
            ("C", "S"): (5, 5, 5),
        },
    )
    problem = closed_problem(stops=["A", "B", "C"])
    nn = solve_nearest_neighbor(problem, matrix)
    improved = improve_with_two_opt(
        problem, matrix, nn.route, max_iterations=50
    )
    assert improved.route[0] == "S"
    assert improved.route[-1] == "S"
    validate_route_invariants(improved.route, problem)


def test_improves_deliberately_poor_route() -> None:
    matrix = poor_open_route_matrix()
    problem = normalize_multi_stop_problem(
        origin_id="S",
        stop_ids=["A", "B", "C"],
        destination_id="T",
        tour_type=TourType.OPEN,
        weight_type=open_problem().weight_type,
    )
    # Force a known poor order
    poor = ["S", "A", "B", "C", "T"]
    improved = improve_with_two_opt(
        problem, matrix, poor, max_iterations=100
    )
    assert improved.feasible
    assert improved.initial_cost is not None
    assert improved.final_cost is not None
    assert improved.final_cost <= improved.initial_cost + FLOAT_TOLERANCE


def test_terminates_when_no_improvement() -> None:
    matrix = matrix_from_weights(
        ["S", "A", "T"],
        {
            ("S", "A"): (1, 1, 1),
            ("A", "T"): (1, 1, 1),
        },
    )
    problem = open_problem(stops=["A"])
    result = improve_with_two_opt(
        problem, matrix, ["S", "A", "T"], max_iterations=10
    )
    assert result.feasible
    assert result.iterations is not None
    assert result.iterations >= 1


def test_respects_iteration_limit() -> None:
    matrix = poor_open_route_matrix()
    problem = normalize_multi_stop_problem(
        origin_id="S",
        stop_ids=["A", "B", "C"],
        destination_id="T",
        tour_type=TourType.OPEN,
        weight_type=open_problem().weight_type,
    )
    result = improve_with_two_opt(
        problem, matrix, ["S", "A", "B", "C", "T"], max_iterations=1
    )
    assert result.iterations is not None
    assert result.iterations <= 1


def test_does_not_mutate_input_route() -> None:
    matrix = poor_open_route_matrix()
    problem = normalize_multi_stop_problem(
        origin_id="S",
        stop_ids=["A", "B", "C"],
        destination_id="T",
        tour_type=TourType.OPEN,
        weight_type=open_problem().weight_type,
    )
    original = ["S", "A", "B", "C", "T"]
    snapshot = list(original)
    improve_with_two_opt(problem, matrix, original, max_iterations=50)
    assert original == snapshot


def test_optimization_history_present() -> None:
    matrix = poor_open_route_matrix()
    problem = normalize_multi_stop_problem(
        origin_id="S",
        stop_ids=["A", "B", "C"],
        destination_id="T",
        tour_type=TourType.OPEN,
        weight_type=open_problem().weight_type,
    )
    result = improve_with_two_opt(
        problem, matrix, ["S", "A", "B", "C", "T"], max_iterations=50
    )
    assert len(result.optimization_history) >= 1
    assert result.optimization_history[0].iteration == 0
