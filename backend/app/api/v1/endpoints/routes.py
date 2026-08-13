"""Route graph + shortest-path + multi-stop endpoints."""

from __future__ import annotations

from fastapi import APIRouter, Depends

from app.api.deps import get_route_optimization_service
from app.api.v1.schemas.routes import (
    GraphBuildRequest,
    GraphBuildResponse,
    MultiStopOptimizeRequest,
    MultiStopOptimizeResponse,
    ShortestPathRequest,
    ShortestPathResponse,
)
from app.services.route_optimization_service import RouteOptimizationService

router = APIRouter(prefix="/route", tags=["route"])


@router.post("/shortest-path", response_model=ShortestPathResponse)
async def shortest_path(
    payload: ShortestPathRequest,
    service: RouteOptimizationService = Depends(get_route_optimization_service),
) -> ShortestPathResponse:
    result = await service.shortest_path(
        origin=payload.origin,
        destination=payload.destination,
        place_ids=payload.place_ids,
        weight=payload.weight,
        algorithm=payload.algorithm,
    )
    return ShortestPathResponse.from_result(result)


@router.post("/optimize", response_model=MultiStopOptimizeResponse)
async def optimize_multi_stop(
    payload: MultiStopOptimizeRequest,
    service: RouteOptimizationService = Depends(get_route_optimization_service),
) -> MultiStopOptimizeResponse:
    result = await service.optimize_multi_stop(
        origin=payload.origin,
        stops=payload.stops,
        destination=payload.destination,
        weight=payload.weight,
        algorithm=payload.algorithm,
        tour_type=payload.tour_type,
    )
    return MultiStopOptimizeResponse.from_route(result)


@router.post("/graph", response_model=GraphBuildResponse)
async def build_graph(
    payload: GraphBuildRequest,
    service: RouteOptimizationService = Depends(get_route_optimization_service),
) -> GraphBuildResponse:
    places = await service.resolve_places(payload.place_ids)
    graph = await service.build_graph([str(place.id) for place in places])
    meta = graph.metadata()
    return GraphBuildResponse(
        nodes=int(meta["nodes"]),
        edges=int(meta["edges"]),
        directed=bool(meta["directed"]),
        direction=str(meta["direction"]),
        place_ids=[str(place.id) for place in places],
    )
