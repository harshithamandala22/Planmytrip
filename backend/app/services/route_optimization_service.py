"""Application service around graph construction + route optimization.

Orchestrates:
    Places → Route matrix → WeightedGraph → Dijkstra / A* → Result
    Places → Route matrix → MultiStopOptimizer → MultiStopRoute

Algorithm implementations stay in ``app.algorithms``; this service only wires
providers, validates inputs, and chooses strategies.
"""

from __future__ import annotations

from dataclasses import dataclass, replace

from app.algorithms.constants import FLOAT_TOLERANCE
from app.algorithms.graph.builder import build_weighted_graph
from app.algorithms.graph.graph import WeightedGraph
from app.algorithms.graph.types import WeightType
from app.algorithms.shortest_path.base import (
    ShortestPathAlgorithmName,
    get_shortest_path_algorithm,
)
from app.algorithms.shortest_path.result import ShortestPathResult
from app.algorithms.tsp.base import get_multi_stop_optimizer
from app.algorithms.tsp.problem import normalize_multi_stop_problem
from app.config import Settings, get_settings
from app.core.exceptions import NotFoundError, ValidationAppError
from app.core.logging import get_logger
from app.domain.multi_stop import MultiStopAlgorithmName, MultiStopRoute, TourType
from app.domain.place import Place
from app.domain.route import RouteMatrix
from app.optimization.strategy.selection import (
    select_multi_stop_algorithm,
    should_run_exact_dp,
)
from app.providers.places.base import PlaceProvider
from app.providers.places.demo_data import DEMO_PLACES
from app.providers.routes.base import RouteProvider

logger = get_logger(__name__)


@dataclass(frozen=True, slots=True)
class AlgorithmComparisonResult:
    problem_origin: str
    problem_destination: str
    weight: WeightType
    results: tuple[ShortestPathResult, ShortestPathResult]
    same_optimal_cost: bool
    nodes_explored_difference: int
    graph_nodes: int | None = None
    graph_edges: int | None = None
    graph_directed: bool = True
    places: tuple[dict[str, str | float], ...] = ()


@dataclass(frozen=True, slots=True)
class MultiStopSkippedAlgorithm:
    algorithm: str
    reason: str


@dataclass(frozen=True, slots=True)
class MultiStopComparisonResult:
    origin: str
    destination: str | None
    weight: WeightType
    tour_type: TourType
    n: int
    results: tuple[MultiStopRoute, ...]
    skipped: tuple[MultiStopSkippedAlgorithm, ...]
    best_feasible_algorithm: str | None
    dp_not_worse_than_heuristics: bool | None
    selection: dict[str, str | int] | None = None
    places: tuple[dict[str, str | float], ...] = ()


class RouteOptimizationService:
    def __init__(
        self,
        place_provider: PlaceProvider,
        route_provider: RouteProvider,
        settings: Settings | None = None,
    ) -> None:
        self._place_provider = place_provider
        self._route_provider = route_provider
        self._settings = settings or get_settings()

    async def resolve_places(
        self,
        place_refs: list[str],
        *,
        min_places: int = 2,
    ) -> list[Place]:
        """Resolve a list of place UUID / provider_place_id / name references."""
        if not place_refs:
            raise ValidationAppError(
                "At least one place reference is required.",
                details={"field": "place_ids"},
            )

        catalog = await self._catalog()
        by_uuid = {str(place.id): place for place in catalog}
        by_provider_id = {place.provider_place_id: place for place in catalog}
        by_name = {place.name.strip().lower(): place for place in catalog}

        resolved: list[Place] = []
        seen: set[str] = set()
        missing: list[str] = []

        for ref in place_refs:
            key = ref.strip()
            if not key:
                continue
            place = (
                by_uuid.get(key)
                or by_provider_id.get(key)
                or by_name.get(key.lower())
            )
            if place is None:
                try:
                    place = await self._place_provider.resolve_place(query=key)
                except Exception:
                    missing.append(key)
                    continue
            place_key = str(place.id)
            if place_key in seen:
                continue
            seen.add(place_key)
            resolved.append(place)

        if missing:
            raise NotFoundError(
                "One or more places could not be resolved.",
                details={"missing": missing},
            )
        if len(resolved) < min_places:
            raise ValidationAppError(
                f"At least {min_places} distinct place(s) are required.",
                details={"resolved_count": len(resolved), "min_places": min_places},
            )
        return resolved

    async def build_graph(self, place_refs: list[str]) -> WeightedGraph:
        places = await self.resolve_places(place_refs)
        matrix = await self._route_provider.build_matrix(places)
        graph = build_weighted_graph(places, matrix)
        logger.info(
            "graph_built",
            nodes=graph.node_count(),
            edges=graph.edge_count(),
            route_provider=self._route_provider.name,
        )
        return graph

    async def shortest_path(
        self,
        *,
        origin: str,
        destination: str,
        place_ids: list[str] | None = None,
        weight: WeightType = WeightType.TRAVEL_TIME,
        algorithm: ShortestPathAlgorithmName | str = ShortestPathAlgorithmName.DIJKSTRA,
    ) -> ShortestPathResult:
        """Build a graph and run the selected shortest-path algorithm."""
        graph, origin_place, destination_place = await self._prepare_graph(
            origin=origin,
            destination=destination,
            place_ids=place_ids,
        )
        solver = get_shortest_path_algorithm(
            algorithm,
            max_speed_kmh=self._settings.astar_max_speed_kmh,
        )
        result = solver.find_path(
            graph,
            str(origin_place.id),
            str(destination_place.id),
            weight_type=weight,
        )

        logger.info(
            "shortest_path_computed",
            algorithm=result.algorithm,
            found=result.found,
            nodes_explored=result.nodes_explored,
            execution_time_ms=result.execution_time_ms,
            weight_type=weight.value,
        )
        return result

    async def compare_shortest_path_algorithms(
        self,
        *,
        origin: str,
        destination: str,
        place_ids: list[str] | None = None,
        weight: WeightType = WeightType.TRAVEL_TIME,
    ) -> AlgorithmComparisonResult:
        """Run Dijkstra and A* on the same prepared graph and compare metrics."""
        graph, origin_place, destination_place = await self._prepare_graph(
            origin=origin,
            destination=destination,
            place_ids=place_ids,
        )

        dijkstra_solver = get_shortest_path_algorithm(
            ShortestPathAlgorithmName.DIJKSTRA,
            max_speed_kmh=self._settings.astar_max_speed_kmh,
        )
        astar_solver = get_shortest_path_algorithm(
            ShortestPathAlgorithmName.ASTAR,
            max_speed_kmh=self._settings.astar_max_speed_kmh,
        )

        origin_id = str(origin_place.id)
        destination_id = str(destination_place.id)

        dijkstra_result = dijkstra_solver.find_path(
            graph, origin_id, destination_id, weight_type=weight
        )
        astar_result = astar_solver.find_path(
            graph, origin_id, destination_id, weight_type=weight
        )

        same_cost = False
        if dijkstra_result.found and astar_result.found:
            same_cost = (
                abs(dijkstra_result.total_weight - astar_result.total_weight)
                <= FLOAT_TOLERANCE
            )
        elif not dijkstra_result.found and not astar_result.found:
            same_cost = True

        nodes_diff = abs(dijkstra_result.nodes_explored - astar_result.nodes_explored)

        logger.info(
            "shortest_path_algorithms_compared",
            same_optimal_cost=same_cost,
            dijkstra_nodes=dijkstra_result.nodes_explored,
            astar_nodes=astar_result.nodes_explored,
            weight_type=weight.value,
        )

        meta = graph.metadata()
        place_views: tuple[dict[str, str | float], ...] = tuple(
            {
                "id": str(node.id),
                "name": str(node.name),
                "latitude": float(node.latitude),
                "longitude": float(node.longitude),
            }
            for node in graph.nodes()
        )

        return AlgorithmComparisonResult(
            problem_origin=origin_place.name,
            problem_destination=destination_place.name,
            weight=weight,
            results=(dijkstra_result, astar_result),
            same_optimal_cost=same_cost,
            nodes_explored_difference=nodes_diff,
            graph_nodes=int(meta.get("nodes", 0)),
            graph_edges=int(meta.get("edges", 0)),
            graph_directed=bool(meta.get("directed", True)),
            places=place_views,
        )

    async def optimize_multi_stop(
        self,
        *,
        origin: str,
        stops: list[str],
        destination: str | None = None,
        weight: WeightType = WeightType.TRAVEL_TIME,
        algorithm: MultiStopAlgorithmName | str = MultiStopAlgorithmName.AUTO,
        tour_type: TourType | str = TourType.OPEN,
    ) -> MultiStopRoute:
        """Order stops using DP Bitmask / Nearest Neighbor / 2-opt."""
        tour = TourType(str(tour_type).upper())
        if len(stops) > self._settings.multi_stop_max_n:
            raise ValidationAppError(
                f"Too many stops for multi-stop optimization "
                f"(max {self._settings.multi_stop_max_n}).",
                details={
                    "stops": len(stops),
                    "max": self._settings.multi_stop_max_n,
                },
            )
        places, names, matrix = await self._prepare_multi_stop_matrix(
            origin=origin,
            stops=stops,
            destination=destination,
            tour_type=tour,
        )

        origin_place = self._match_ref(origin, places)
        dest_place = (
            self._match_ref(destination, places)
            if destination and tour is TourType.OPEN
            else None
        )
        stop_places = [self._match_ref(ref, places) for ref in stops]

        problem = normalize_multi_stop_problem(
            origin_id=str(origin_place.id),
            stop_ids=[str(p.id) for p in stop_places],
            destination_id=str(dest_place.id) if dest_place else None,
            tour_type=tour,
            weight_type=weight,
        )

        selection = select_multi_stop_algorithm(
            requested=algorithm,
            n=problem.n,
            settings=self._settings,
        )
        optimizer = get_multi_stop_optimizer(
            selection.algorithm,
            max_iterations=self._settings.two_opt_max_iterations,
        )
        result = optimizer.optimize(
            problem,
            matrix,
            names=names,
            selection_reason=selection.selection_reason,
        )

        logger.info(
            "multi_stop_optimized",
            algorithm=result.algorithm,
            feasible=result.feasible,
            optimal=result.optimal,
            n=problem.n,
            selection_reason=selection.selection_reason,
            execution_time_ms=result.execution_time_ms,
        )
        return result

    async def compare_multi_stop_algorithms(
        self,
        *,
        origin: str,
        stops: list[str],
        destination: str | None = None,
        weight: WeightType = WeightType.TRAVEL_TIME,
        tour_type: TourType | str = TourType.OPEN,
    ) -> MultiStopComparisonResult:
        """Compare DP (when affordable), Nearest Neighbor, and NN+2-opt."""
        tour = TourType(str(tour_type).upper())
        if len(stops) > self._settings.multi_stop_max_n:
            raise ValidationAppError(
                f"Too many stops for multi-stop comparison "
                f"(max {self._settings.multi_stop_max_n}).",
                details={
                    "stops": len(stops),
                    "max": self._settings.multi_stop_max_n,
                },
            )
        places, names, matrix = await self._prepare_multi_stop_matrix(
            origin=origin,
            stops=stops,
            destination=destination,
            tour_type=tour,
        )

        origin_place = self._match_ref(origin, places)
        dest_place = (
            self._match_ref(destination, places)
            if destination and tour is TourType.OPEN
            else None
        )
        stop_places = [self._match_ref(ref, places) for ref in stops]

        problem = normalize_multi_stop_problem(
            origin_id=str(origin_place.id),
            stop_ids=[str(p.id) for p in stop_places],
            destination_id=str(dest_place.id) if dest_place else None,
            tour_type=tour,
            weight_type=weight,
        )

        results: list[MultiStopRoute] = []
        skipped: list[MultiStopSkippedAlgorithm] = []

        run_dp = should_run_exact_dp(problem.n, self._settings)
        if run_dp:
            dp = get_multi_stop_optimizer(MultiStopAlgorithmName.DP_BITMASK).optimize(
                problem, matrix, names=names
            )
            results.append(dp)
        else:
            skipped.append(
                MultiStopSkippedAlgorithm(
                    algorithm=MultiStopAlgorithmName.DP_BITMASK.value,
                    reason=(
                        f"DP Bitmask skipped because N={problem.n} exceeds "
                        f"configured exact-optimization threshold "
                        f"TSP_BITMASK_MAX_N={self._settings.tsp_bitmask_max_n}."
                    ),
                )
            )

        nn = get_multi_stop_optimizer(
            MultiStopAlgorithmName.NEAREST_NEIGHBOR
        ).optimize(problem, matrix, names=names)
        results.append(nn)

        nn2 = get_multi_stop_optimizer(
            MultiStopAlgorithmName.NEAREST_NEIGHBOR_2OPT,
            max_iterations=self._settings.two_opt_max_iterations,
        ).optimize(problem, matrix, names=names)
        results.append(nn2)

        # If DP ran, mark heuristics that match DP cost as optimality_verified.
        if run_dp and results[0].feasible:
            dp_cost = results[0].total_weight
            verified: list[MultiStopRoute] = [results[0]]
            for item in results[1:]:
                if item.feasible and abs(item.total_weight - dp_cost) <= FLOAT_TOLERANCE:
                    verified.append(replace(item, optimality_verified=True))
                else:
                    verified.append(item)
            results = verified

        dp_not_worse: bool | None = None
        if run_dp and results and results[0].feasible:
            dp_cost = results[0].total_weight
            heuristic_costs = [
                r.total_weight for r in results[1:] if r.feasible
            ]
            if heuristic_costs:
                dp_not_worse = all(
                    dp_cost <= h + FLOAT_TOLERANCE for h in heuristic_costs
                )

        feasible_sorted = sorted(
            [r for r in results if r.feasible],
            key=lambda r: r.total_weight,
        )
        best = feasible_sorted[0].algorithm if feasible_sorted else None

        auto = select_multi_stop_algorithm(
            requested=MultiStopAlgorithmName.AUTO,
            n=problem.n,
            settings=self._settings,
        )
        place_views: tuple[dict[str, str | float], ...] = tuple(
            {
                "id": str(p.id),
                "name": str(p.name),
                "latitude": float(p.latitude),
                "longitude": float(p.longitude),
            }
            for p in places
        )

        logger.info(
            "multi_stop_algorithms_compared",
            n=problem.n,
            results=len(results),
            skipped=len(skipped),
            best=best,
        )

        return MultiStopComparisonResult(
            origin=origin_place.name,
            destination=dest_place.name if dest_place else (
                origin_place.name if tour is TourType.CLOSED else None
            ),
            weight=weight,
            tour_type=tour,
            n=problem.n,
            results=tuple(results),
            skipped=tuple(skipped),
            best_feasible_algorithm=best,
            dp_not_worse_than_heuristics=dp_not_worse,
            selection={
                "selected_algorithm": auto.algorithm.value,
                "selection_reason": auto.selection_reason,
                "n": problem.n,
                "threshold": self._settings.tsp_bitmask_max_n,
            },
            places=place_views,
        )

    async def _prepare_multi_stop_matrix(
        self,
        *,
        origin: str,
        stops: list[str],
        destination: str | None,
        tour_type: TourType,
    ) -> tuple[list[Place], dict[str, str], RouteMatrix]:
        refs: list[str] = [origin, *stops]
        if destination and tour_type is TourType.OPEN:
            refs.append(destination)

        places = await self.resolve_places(refs, min_places=1)
        names = {str(place.id): place.name for place in places}

        if len(places) == 1:
            matrix = RouteMatrix(legs=(), place_ids=(str(places[0].id),))
        else:
            matrix = await self._route_provider.build_matrix(places)

        return places, names, matrix

    async def _prepare_graph(
        self,
        *,
        origin: str,
        destination: str,
        place_ids: list[str] | None,
    ) -> tuple[WeightedGraph, Place, Place]:
        refs = list(place_ids or [])
        for ref in (origin, destination):
            if ref not in refs:
                refs.append(ref)

        places = await self.resolve_places(refs)
        origin_place = self._match_ref(origin, places)
        destination_place = self._match_ref(destination, places)

        matrix = await self._route_provider.build_matrix(places)
        graph = build_weighted_graph(places, matrix)
        return graph, origin_place, destination_place

    async def _catalog(self) -> list[Place]:
        if self._place_provider.name == "demo":
            return list(DEMO_PLACES)
        return []

    @staticmethod
    def _match_ref(ref: str, places: list[Place]) -> Place:
        key = ref.strip()
        for place in places:
            if (
                str(place.id) == key
                or place.provider_place_id == key
                or place.name.strip().lower() == key.lower()
            ):
                return place
        raise NotFoundError(
            f"Place reference '{ref}' was not found among resolved places.",
            details={"ref": ref},
        )
