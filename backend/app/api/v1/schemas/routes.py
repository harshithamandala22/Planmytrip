"""Route / shortest-path / multi-stop API DTOs."""

from __future__ import annotations

from pydantic import BaseModel, Field

from app.algorithms.graph.types import WeightType
from app.algorithms.shortest_path.base import ShortestPathAlgorithmName
from app.algorithms.shortest_path.result import ShortestPathResult
from app.domain.multi_stop import MultiStopAlgorithmName, MultiStopRoute, TourType
from app.services.route_optimization_service import (
    AlgorithmComparisonResult,
    MultiStopComparisonResult,
)


class ShortestPathRequest(BaseModel):
    origin: str = Field(..., min_length=1, examples=["demo:chennai:kapaleeshwarar-temple"])
    destination: str = Field(..., min_length=1, examples=["demo:chennai:marina-beach"])
    weight: WeightType = Field(default=WeightType.TRAVEL_TIME)
    algorithm: ShortestPathAlgorithmName = Field(
        default=ShortestPathAlgorithmName.DIJKSTRA,
        description="Shortest-path algorithm. Defaults to DIJKSTRA for Phase 3 compatibility.",
    )
    place_ids: list[str] | None = Field(
        default=None,
        description="Optional intermediate / candidate place ids that define the graph. "
        "When omitted, the graph is built from origin + destination only.",
    )


class ShortestPathResponse(BaseModel):
    algorithm: str
    found: bool
    path: list[str]
    path_names: list[str]
    weight_type: WeightType
    total_weight: float
    total_distance_km: float
    total_travel_time_minutes: float
    total_cost: float
    nodes_explored: int
    execution_time_ms: float
    message: str | None = None
    exploration_order: list[str] = Field(default_factory=list)

    @classmethod
    def from_result(cls, result: ShortestPathResult) -> ShortestPathResponse:
        return cls(
            algorithm=result.algorithm,
            found=result.found,
            path=list(result.path),
            path_names=list(result.path_names),
            weight_type=result.weight_type,
            total_weight=result.total_weight if result.found else 0.0,
            total_distance_km=result.total_distance_km,
            total_travel_time_minutes=result.total_travel_time_minutes,
            total_cost=result.total_cost,
            nodes_explored=result.nodes_explored,
            execution_time_ms=result.execution_time_ms,
            message=result.message,
            exploration_order=list(result.exploration_order),
        )


class AlgorithmCompareRequest(BaseModel):
    origin: str = Field(..., min_length=1)
    destination: str = Field(..., min_length=1)
    weight: WeightType = Field(default=WeightType.TRAVEL_TIME)
    place_ids: list[str] | None = None
    include_trace: bool = Field(
        default=False,
        description="When true, include exploration_order for playground visualization.",
    )


class AlgorithmCompareResultItem(BaseModel):
    algorithm: str
    found: bool
    total_weight: float
    total_distance_km: float
    total_travel_time_minutes: float
    total_cost: float
    nodes_explored: int
    execution_time_ms: float
    path: list[str]
    path_names: list[str]
    exploration_order: list[str] = Field(default_factory=list)
    message: str | None = None


class AlgorithmCompareProblem(BaseModel):
    origin: str
    destination: str
    weight: WeightType


class AlgorithmCompareSummary(BaseModel):
    same_optimal_cost: bool
    nodes_explored_difference: int
    nodes_explored_reduction_percent: float | None = None


class GraphPlaceNode(BaseModel):
    id: str
    name: str
    latitude: float
    longitude: float


class GraphSummaryView(BaseModel):
    nodes: int
    edges: int
    directed: bool
    weight: str
    travel_mode: str = "DRIVING"


class AlgorithmCompareResponse(BaseModel):
    problem: AlgorithmCompareProblem
    results: list[AlgorithmCompareResultItem]
    comparison: AlgorithmCompareSummary
    graph: GraphSummaryView | None = None
    places: list[GraphPlaceNode] = Field(default_factory=list)
    include_trace: bool = False

    @classmethod
    def from_result(
        cls,
        result: AlgorithmComparisonResult,
        *,
        include_trace: bool = False,
    ) -> AlgorithmCompareResponse:
        dijkstra_nodes = result.results[0].nodes_explored if result.results else 0
        astar_nodes = result.results[1].nodes_explored if len(result.results) > 1 else 0
        reduction = None
        if dijkstra_nodes > 0:
            reduction = round(
                ((dijkstra_nodes - astar_nodes) / dijkstra_nodes) * 100.0, 1
            )

        items = [
            AlgorithmCompareResultItem(
                algorithm=item.algorithm,
                found=item.found,
                total_weight=item.total_weight if item.found else 0.0,
                total_distance_km=item.total_distance_km,
                total_travel_time_minutes=item.total_travel_time_minutes,
                total_cost=item.total_cost,
                nodes_explored=item.nodes_explored,
                execution_time_ms=item.execution_time_ms,
                path=list(item.path),
                path_names=list(item.path_names),
                exploration_order=(
                    list(item.exploration_order) if include_trace else []
                ),
                message=item.message,
            )
            for item in result.results
        ]
        places = [
            GraphPlaceNode(
                id=str(p["id"]),
                name=str(p["name"]),
                latitude=float(p["latitude"]),
                longitude=float(p["longitude"]),
            )
            for p in result.places
        ]
        graph = None
        if result.graph_nodes is not None and result.graph_edges is not None:
            graph = GraphSummaryView(
                nodes=result.graph_nodes,
                edges=result.graph_edges,
                directed=result.graph_directed,
                weight=result.weight.value,
            )
        return cls(
            problem=AlgorithmCompareProblem(
                origin=result.problem_origin,
                destination=result.problem_destination,
                weight=result.weight,
            ),
            results=items,
            comparison=AlgorithmCompareSummary(
                same_optimal_cost=result.same_optimal_cost,
                nodes_explored_difference=result.nodes_explored_difference,
                nodes_explored_reduction_percent=reduction,
            ),
            graph=graph,
            places=places,
            include_trace=include_trace,
        )


class GraphBuildRequest(BaseModel):
    place_ids: list[str] = Field(..., min_length=2)


class GraphBuildResponse(BaseModel):
    nodes: int
    edges: int
    directed: bool
    direction: str
    place_ids: list[str]


class MultiStopOptimizeRequest(BaseModel):
    origin: str = Field(..., min_length=1)
    stops: list[str] = Field(default_factory=list, max_length=250)
    destination: str | None = Field(
        default=None,
        description="Fixed end for OPEN tours. Ignored for CLOSED (returns to origin).",
    )
    weight: WeightType = Field(default=WeightType.TRAVEL_TIME)
    algorithm: MultiStopAlgorithmName = Field(default=MultiStopAlgorithmName.AUTO)
    tour_type: TourType = Field(default=TourType.OPEN)


class OptimizationHistoryItem(BaseModel):
    iteration: int
    cost: float


class MultiStopOptimizeResponse(BaseModel):
    feasible: bool
    algorithm: str
    optimal: bool
    optimality_verified: bool = False
    tour_type: TourType
    weight_type: WeightType
    origin: str
    origin_name: str
    destination: str | None = None
    destination_name: str | None = None
    route: list[str]
    route_names: list[str]
    ordered_stops: list[str]
    total_weight: float
    total_distance_km: float
    total_travel_time_minutes: float
    total_cost: float
    number_of_stops: int
    execution_time_ms: float
    selection_reason: str | None = None
    dp_states: int | None = None
    iterations: int | None = None
    initial_cost: float | None = None
    final_cost: float | None = None
    improvement_percent: float | None = None
    improvement_absolute: float | None = None
    optimization_history: list[OptimizationHistoryItem] = Field(default_factory=list)
    construction_steps: list[dict[str, object]] = Field(default_factory=list)
    metadata: dict[str, str | int | float | bool] = Field(default_factory=dict)
    reason: str | None = None
    message: str | None = None

    @classmethod
    def from_route(
        cls,
        result: MultiStopRoute,
        *,
        include_trace: bool = False,
    ) -> MultiStopOptimizeResponse:
        return cls(
            feasible=result.feasible,
            algorithm=result.algorithm,
            optimal=result.optimal,
            optimality_verified=result.optimality_verified,
            tour_type=result.tour_type,
            weight_type=WeightType(result.weight_type),
            origin=result.origin_id,
            origin_name=result.origin_name,
            destination=result.destination_id,
            destination_name=result.destination_name,
            route=list(result.route),
            route_names=list(result.route_names),
            ordered_stops=list(result.ordered_stops),
            total_weight=result.total_weight if result.feasible else 0.0,
            total_distance_km=result.total_distance_km,
            total_travel_time_minutes=result.total_travel_time_minutes,
            total_cost=result.total_cost,
            number_of_stops=result.number_of_stops,
            execution_time_ms=result.execution_time_ms,
            selection_reason=result.selection_reason,
            dp_states=result.dp_states,
            iterations=result.iterations,
            initial_cost=result.initial_cost,
            final_cost=result.final_cost,
            improvement_percent=result.improvement_percent,
            improvement_absolute=result.improvement_absolute,
            optimization_history=[
                OptimizationHistoryItem(iteration=e.iteration, cost=e.cost)
                for e in result.optimization_history
            ],
            construction_steps=(
                [
                    {
                        "step": s.step,
                        "current_place_id": s.current_place_id,
                        "current_place_name": s.current_place_name,
                        "chosen_place_id": s.chosen_place_id,
                        "chosen_place_name": s.chosen_place_name,
                        "edge_cost": s.edge_cost,
                        "remaining_count": s.remaining_count,
                    }
                    for s in result.construction_steps
                ]
                if include_trace
                else []
            ),
            metadata=dict(result.metadata) if include_trace else {},
            reason=result.reason,
            message=result.message,
        )


class MultiStopCompareRequest(BaseModel):
    origin: str = Field(..., min_length=1)
    stops: list[str] = Field(default_factory=list, max_length=250)
    destination: str | None = None
    weight: WeightType = Field(default=WeightType.DISTANCE)
    tour_type: TourType = Field(default=TourType.OPEN)
    include_trace: bool = Field(
        default=False,
        description="When true, include NN construction steps and 2-opt history details.",
    )


class MultiStopCompareResultItem(BaseModel):
    algorithm: str
    feasible: bool
    optimal: bool
    optimality_verified: bool = False
    total_weight: float
    total_distance_km: float
    total_travel_time_minutes: float
    total_cost: float
    execution_time_ms: float
    route: list[str]
    route_names: list[str]
    dp_states: int | None = None
    iterations: int | None = None
    initial_cost: float | None = None
    final_cost: float | None = None
    improvement_percent: float | None = None
    optimization_history: list[OptimizationHistoryItem] = Field(default_factory=list)
    construction_steps: list[dict[str, object]] = Field(default_factory=list)
    metadata: dict[str, str | int | float | bool] = Field(default_factory=dict)
    selection_reason: str | None = None
    message: str | None = None


class MultiStopCompareSkipped(BaseModel):
    algorithm: str
    reason: str


class MultiStopCompareResponse(BaseModel):
    mode: str = "multi_stop"
    problem: dict[str, str | int | None]
    results: list[MultiStopCompareResultItem]
    skipped: list[MultiStopCompareSkipped] = Field(default_factory=list)
    best_feasible_algorithm: str | None = None
    dp_not_worse_than_heuristics: bool | None = None
    selection: dict[str, str | int] | None = None
    include_trace: bool = False
    places: list[GraphPlaceNode] = Field(default_factory=list)

    @classmethod
    def from_result(
        cls,
        result: MultiStopComparisonResult,
        *,
        include_trace: bool = False,
    ) -> MultiStopCompareResponse:
        return cls(
            problem={
                "origin": result.origin,
                "destination": result.destination,
                "weight": result.weight.value,
                "tour_type": result.tour_type.value,
                "n": result.n,
            },
            results=[
                MultiStopCompareResultItem(
                    algorithm=item.algorithm,
                    feasible=item.feasible,
                    optimal=item.optimal,
                    optimality_verified=item.optimality_verified,
                    total_weight=item.total_weight if item.feasible else 0.0,
                    total_distance_km=item.total_distance_km,
                    total_travel_time_minutes=item.total_travel_time_minutes,
                    total_cost=item.total_cost,
                    execution_time_ms=item.execution_time_ms,
                    route=list(item.route),
                    route_names=list(item.route_names),
                    dp_states=item.dp_states,
                    iterations=item.iterations,
                    initial_cost=item.initial_cost,
                    final_cost=item.final_cost,
                    improvement_percent=item.improvement_percent,
                    optimization_history=[
                        OptimizationHistoryItem(iteration=e.iteration, cost=e.cost)
                        for e in item.optimization_history
                    ],
                    construction_steps=(
                        [
                            {
                                "step": s.step,
                                "current_place_id": s.current_place_id,
                                "current_place_name": s.current_place_name,
                                "chosen_place_id": s.chosen_place_id,
                                "chosen_place_name": s.chosen_place_name,
                                "edge_cost": s.edge_cost,
                                "remaining_count": s.remaining_count,
                            }
                            for s in item.construction_steps
                        ]
                        if include_trace
                        else []
                    ),
                    metadata=dict(item.metadata) if include_trace else {},
                    selection_reason=item.selection_reason,
                    message=item.message or item.reason,
                )
                for item in result.results
            ],
            skipped=[
                MultiStopCompareSkipped(algorithm=s.algorithm, reason=s.reason)
                for s in result.skipped
            ],
            best_feasible_algorithm=result.best_feasible_algorithm,
            dp_not_worse_than_heuristics=result.dp_not_worse_than_heuristics,
            selection=result.selection,
            include_trace=include_trace,
            places=[
                GraphPlaceNode(
                    id=str(p["id"]),
                    name=str(p["name"]),
                    latitude=float(p["latitude"]),
                    longitude=float(p["longitude"]),
                )
                for p in result.places
            ],
        )
