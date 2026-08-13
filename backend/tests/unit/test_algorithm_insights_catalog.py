"""Phase 12: algorithm catalog + NN construction steps."""

from __future__ import annotations

from app.algorithms.graph.types import WeightType
from app.algorithms.heuristics.nearest_neighbor import solve_nearest_neighbor
from app.algorithms.shortest_path.result import ShortestPathResult
from app.algorithms.tsp.problem import MultiStopProblem
from app.api.v1.schemas.algorithm_insights import AlgorithmCatalogResponse
from app.api.v1.schemas.routes import AlgorithmCompareResponse, MultiStopCompareResponse
from app.config import get_settings
from app.domain.multi_stop import TourType
from app.domain.route import RouteLeg, RouteMatrix
from app.services.route_optimization_service import (
    AlgorithmComparisonResult,
    MultiStopComparisonResult,
)


def test_catalog_uses_configured_threshold() -> None:
    settings = get_settings()
    catalog = AlgorithmCatalogResponse.build(settings)
    assert catalog.tsp_bitmask_max_n == settings.tsp_bitmask_max_n
    assert catalog.two_opt_max_iterations == settings.two_opt_max_iterations
    assert any(a.id == "DIJKSTRA" for a in catalog.algorithms)
    assert any(row.n == 8 and row.table_cells == 8 * (1 << 8) for row in catalog.dp_growth)


def test_compare_response_strips_trace_by_default() -> None:
    dijkstra = ShortestPathResult(
        algorithm="DIJKSTRA",
        found=True,
        path=["a", "b"],
        path_names=["A", "B"],
        weight_type=WeightType.TRAVEL_TIME,
        total_weight=10.0,
        total_distance_km=1.0,
        total_travel_time_minutes=10.0,
        total_cost=1.0,
        nodes_explored=5,
        execution_time_ms=0.5,
        exploration_order=["a", "b"],
        message=None,
    )
    astar = ShortestPathResult(
        algorithm="ASTAR",
        found=True,
        path=["a", "b"],
        path_names=["A", "B"],
        weight_type=WeightType.TRAVEL_TIME,
        total_weight=10.0,
        total_distance_km=1.0,
        total_travel_time_minutes=10.0,
        total_cost=1.0,
        nodes_explored=3,
        execution_time_ms=0.4,
        exploration_order=["a", "b"],
        message=None,
    )
    domain = AlgorithmComparisonResult(
        problem_origin="A",
        problem_destination="B",
        weight=WeightType.TRAVEL_TIME,
        results=(dijkstra, astar),
        same_optimal_cost=True,
        nodes_explored_difference=2,
    )
    stripped = AlgorithmCompareResponse.from_result(domain, include_trace=False)
    assert stripped.results[0].exploration_order == []
    assert stripped.comparison.nodes_explored_reduction_percent == 40.0

    traced = AlgorithmCompareResponse.from_result(domain, include_trace=True)
    assert traced.results[0].exploration_order == ["a", "b"]


def test_nearest_neighbor_records_construction_steps() -> None:
    ids = ["o", "a", "b"]
    legs = []
    for i, src in enumerate(ids):
        for j, dst in enumerate(ids):
            if i == j:
                continue
            legs.append(
                RouteLeg(
                    origin_place_id=src,
                    destination_place_id=dst,
                    distance_km=float(abs(i - j)),
                    travel_time_minutes=float(abs(i - j) * 10),
                    cost=float(abs(i - j)),
                )
            )
    matrix = RouteMatrix(legs=tuple(legs), place_ids=tuple(ids))
    problem = MultiStopProblem(
        origin_id="o",
        stop_ids=("a", "b"),
        destination_id=None,
        tour_type=TourType.OPEN,
        weight_type=WeightType.DISTANCE,
    )
    result = solve_nearest_neighbor(
        problem, matrix, names={"o": "Origin", "a": "A", "b": "B"}
    )
    assert result.feasible
    assert len(result.construction_steps) >= 2
    assert result.construction_steps[0].current_place_name == "Origin"

    compare = MultiStopComparisonResult(
        origin="Origin",
        destination=None,
        weight=WeightType.DISTANCE,
        tour_type=TourType.OPEN,
        n=2,
        results=(result,),
        skipped=(),
        best_feasible_algorithm=result.algorithm,
        dp_not_worse_than_heuristics=None,
    )
    hidden = MultiStopCompareResponse.from_result(compare, include_trace=False)
    assert hidden.results[0].construction_steps == []
    shown = MultiStopCompareResponse.from_result(compare, include_trace=True)
    assert len(shown.results[0].construction_steps) >= 2
