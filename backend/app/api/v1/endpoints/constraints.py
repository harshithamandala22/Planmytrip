"""Natural-language preference parsing endpoint (Phase 9)."""

from __future__ import annotations

from fastapi import APIRouter, Depends

from app.api.deps import get_preference_extraction_service
from app.api.v1.schemas.constraints import ConstraintParseRequest, ConstraintParseResponse
from app.services.preference_extraction_service import PreferenceExtractionService

router = APIRouter(prefix="/constraints", tags=["constraints"])


@router.post("/parse", response_model=ConstraintParseResponse)
async def parse_constraints(
    payload: ConstraintParseRequest,
    service: PreferenceExtractionService = Depends(get_preference_extraction_service),
) -> ConstraintParseResponse:
    """Extract structured preferences from natural language.

    Does **not** plan routes or itineraries — interpretation only.
    """
    result = await service.extract(payload.text)
    return ConstraintParseResponse.from_result(result)
