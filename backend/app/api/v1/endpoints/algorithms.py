"""Algorithm comparison + Insights catalog endpoints (Phases 4–5, 12)."""

from __future__ import annotations

from fastapi import APIRouter, Depends

from app.api.deps import get_route_optimization_service
from app.api.v1.schemas.algorithm_insights import AlgorithmCatalogResponse
from app.api.v1.schemas.routes import (
    AlgorithmCompareRequest,
    AlgorithmCompareResponse,
    MultiStopCompareRequest,
    MultiStopCompareResponse,
)
from app.config import get_settings
from app.services.route_optimization_service import RouteOptimizationService

router = APIRouter(prefix="/algorithms", tags=["algorithms"])


@router.get("/catalog", response_model=AlgorithmCatalogResponse)
async def algorithm_catalog() -> AlgorithmCatalogResponse:
    """Static complexity / selection metadata for the Algorithm Insights UI."""
    return AlgorithmCatalogResponse.build(get_settings())


@router.post("/compare", response_model=AlgorithmCompareResponse)
async def compare_algorithms(
    payload: AlgorithmCompareRequest,
    service: RouteOptimizationService = Depends(get_route_optimization_service),
) -> AlgorithmCompareResponse:
    """Compare Dijkstra vs A* on a single-pair shortest-path problem."""
    result = await service.compare_shortest_path_algorithms(
        origin=payload.origin,
        destination=payload.destination,
        place_ids=payload.place_ids,
        weight=payload.weight,
    )
    return AlgorithmCompareResponse.from_result(
        result, include_trace=payload.include_trace
    )


@router.post("/compare-multi-stop", response_model=MultiStopCompareResponse)
async def compare_multi_stop_algorithms(
    payload: MultiStopCompareRequest,
    service: RouteOptimizationService = Depends(get_route_optimization_service),
) -> MultiStopCompareResponse:
    """Compare DP Bitmask / Nearest Neighbor / NN+2-opt on a multi-stop problem."""
    result = await service.compare_multi_stop_algorithms(
        origin=payload.origin,
        stops=payload.stops,
        destination=payload.destination,
        weight=payload.weight,
        tour_type=payload.tour_type,
    )
    return MultiStopCompareResponse.from_result(
        result, include_trace=payload.include_trace
    )
