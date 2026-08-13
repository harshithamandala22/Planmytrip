"""Place search and resolution endpoints."""

from __future__ import annotations

from fastapi import APIRouter, Depends

from app.api.deps import get_place_service
from app.api.v1.schemas.places import (
    PlaceResolveRequest,
    PlaceResolveResponse,
    PlaceResponse,
    PlaceSearchRequest,
    PlaceSearchResponse,
)
from app.domain.place import Place, PlaceSelection
from app.services.place_service import PlaceService

router = APIRouter(prefix="/places", tags=["places"])


@router.post("/search", response_model=PlaceSearchResponse)
async def search_places(
    payload: PlaceSearchRequest,
    service: PlaceService = Depends(get_place_service),
) -> PlaceSearchResponse:
    places = await service.search(
        latitude=payload.location.latitude,
        longitude=payload.location.longitude,
        query=payload.query,
        category=payload.category,
        radius_meters=payload.radius,
        limit=payload.limit,
    )
    return PlaceSearchResponse(
        count=len(places),
        places=[PlaceResponse.from_domain(place) for place in places],
    )


@router.post("/resolve", response_model=PlaceResolveResponse)
async def resolve_place(
    payload: PlaceResolveRequest,
    service: PlaceService = Depends(get_place_service),
) -> PlaceResolveResponse:
    result = await service.resolve(
        query=payload.query,
        provider_place_id=payload.provider_place_id,
        latitude=payload.latitude,
        longitude=payload.longitude,
        near_latitude=payload.near.latitude if payload.near else None,
        near_longitude=payload.near.longitude if payload.near else None,
        priority=payload.priority,
    )

    if isinstance(result, PlaceSelection):
        return PlaceResolveResponse(
            place=PlaceResponse.from_domain(result.place),
            priority=result.priority,
        )

    assert isinstance(result, Place)
    return PlaceResolveResponse(place=PlaceResponse.from_domain(result), priority=None)
