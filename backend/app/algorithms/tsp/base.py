"""Multi-stop optimizer strategy abstraction."""

from __future__ import annotations

from collections.abc import Mapping
from typing import Protocol

from app.algorithms.heuristics.nearest_neighbor import solve_nearest_neighbor
from app.algorithms.heuristics.two_opt import improve_with_two_opt
from app.algorithms.tsp.dp_bitmask import solve_tsp_dp_bitmask
from app.algorithms.tsp.problem import MultiStopProblem
from app.core.exceptions import ValidationAppError
from app.domain.multi_stop import MultiStopAlgorithmName, MultiStopRoute
from app.domain.route import RouteMatrix


class MultiStopOptimizer(Protocol):
    @property
    def name(self) -> str:
        ...

    def optimize(
        self,
        problem: MultiStopProblem,
        matrix: RouteMatrix,
        *,
        names: Mapping[str, str] | None = None,
        selection_reason: str | None = None,
    ) -> MultiStopRoute:
        ...


class TspDpBitmaskOptimizer:
    @property
    def name(self) -> str:
        return MultiStopAlgorithmName.DP_BITMASK.value

    def optimize(
        self,
        problem: MultiStopProblem,
        matrix: RouteMatrix,
        *,
        names: Mapping[str, str] | None = None,
        selection_reason: str | None = None,
    ) -> MultiStopRoute:
        return solve_tsp_dp_bitmask(
            problem, matrix, names=names, selection_reason=selection_reason
        )


class NearestNeighborOptimizer:
    @property
    def name(self) -> str:
        return MultiStopAlgorithmName.NEAREST_NEIGHBOR.value

    def optimize(
        self,
        problem: MultiStopProblem,
        matrix: RouteMatrix,
        *,
        names: Mapping[str, str] | None = None,
        selection_reason: str | None = None,
    ) -> MultiStopRoute:
        return solve_nearest_neighbor(
            problem, matrix, names=names, selection_reason=selection_reason
        )


class NearestNeighborTwoOptOptimizer:
    def __init__(self, *, max_iterations: int) -> None:
        self._max_iterations = max_iterations

    @property
    def name(self) -> str:
        return MultiStopAlgorithmName.NEAREST_NEIGHBOR_2OPT.value

    def optimize(
        self,
        problem: MultiStopProblem,
        matrix: RouteMatrix,
        *,
        names: Mapping[str, str] | None = None,
        selection_reason: str | None = None,
    ) -> MultiStopRoute:
        nn = solve_nearest_neighbor(
            problem, matrix, names=names, selection_reason=selection_reason
        )
        if not nn.feasible:
            return nn
        return improve_with_two_opt(
            problem,
            matrix,
            nn.route,
            max_iterations=self._max_iterations,
            names=names,
            selection_reason=selection_reason,
            algorithm_name=self.name,
            base_execution_time_ms=nn.execution_time_ms,
        )


def get_multi_stop_optimizer(
    name: MultiStopAlgorithmName | str,
    *,
    max_iterations: int = 1000,
) -> MultiStopOptimizer:
    normalized = MultiStopAlgorithmName(str(name).upper())
    if normalized is MultiStopAlgorithmName.DP_BITMASK:
        return TspDpBitmaskOptimizer()
    if normalized is MultiStopAlgorithmName.NEAREST_NEIGHBOR:
        return NearestNeighborOptimizer()
    if normalized is MultiStopAlgorithmName.NEAREST_NEIGHBOR_2OPT:
        return NearestNeighborTwoOptOptimizer(max_iterations=max_iterations)
    if normalized is MultiStopAlgorithmName.AUTO:
        raise ValidationAppError(
            "AUTO must be resolved by the selection strategy before get_multi_stop_optimizer.",
            details={"algorithm": normalized.value},
        )
    raise ValidationAppError(
        f"Unsupported multi-stop algorithm: {name}",
        details={"algorithm": str(name)},
    )
