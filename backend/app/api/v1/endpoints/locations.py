"""Location resolution endpoints."""

from __future__ import annotations

from fastapi import APIRouter, Depends

from app.api.deps import get_location_service
from app.api.v1.schemas.locations import LocationResolveRequest, LocationResponse
from app.services.location_service import LocationService

router = APIRouter(prefix="/locations", tags=["locations"])


@router.post("/resolve", response_model=LocationResponse)
async def resolve_location(
    payload: LocationResolveRequest,
    service: LocationService = Depends(get_location_service),
) -> LocationResponse:
    location = await service.resolve(payload.query)
    return LocationResponse.from_domain(location)
