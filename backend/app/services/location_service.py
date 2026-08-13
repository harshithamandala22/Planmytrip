"""Location resolution orchestration.

Flow: user input → (optional Maps URL parse) → PlaceProvider.resolve_location
→ normalized Location → optional persistence. Never returns ORM entities.
"""

from __future__ import annotations

from sqlalchemy import select
from sqlalchemy.ext.asyncio import AsyncSession

from app.core.exceptions import ValidationAppError
from app.core.logging import get_logger
from app.db.mappers import location_from_model, location_to_model
from app.db.models.location import LocationModel
from app.domain.enums import LocationSource
from app.domain.location import Location
from app.providers.places.base import PlaceProvider
from app.providers.places.demo import location_from_coordinates
from app.providers.places.maps_url import is_maps_url, parse_google_maps_url

logger = get_logger(__name__)


class LocationService:
    def __init__(self, provider: PlaceProvider, session: AsyncSession | None = None) -> None:
        self._provider = provider
        self._session = session

    async def resolve(
        self,
        query: str,
        *,
        persist: bool = True,
    ) -> Location:
        cleaned = (query or "").strip()
        if not cleaned:
            raise ValidationAppError(
                "Location query must not be empty.",
                details={"field": "query"},
            )

        if is_maps_url(cleaned):
            location = await self._resolve_from_maps_url(cleaned)
        else:
            location = await self._provider.resolve_location(cleaned)

        if persist and self._session is not None:
            await self._upsert(location)

        logger.info(
            "location_resolved",
            provider=self._provider.name,
            location_id=str(location.id),
            name=location.name,
        )
        return location

    async def _resolve_from_maps_url(self, url: str) -> Location:
        parsed = parse_google_maps_url(url)

        if parsed.provider_place_id:
            try:
                place = await self._provider.get_place_details(parsed.provider_place_id)
                return Location(
                    id=place.id,
                    name=place.name,
                    latitude=place.latitude,
                    longitude=place.longitude,
                    address=place.address,
                    provider=place.provider,
                    provider_place_id=place.provider_place_id,
                    source=LocationSource.GOOGLE_MAPS_URL,
                )
            except Exception:
                # Fall through to coordinates / place name
                pass

        if parsed.place_name:
            try:
                location = await self._provider.resolve_location(parsed.place_name)
                return Location(
                    id=location.id,
                    name=location.name,
                    latitude=location.latitude,
                    longitude=location.longitude,
                    address=location.address,
                    provider=location.provider,
                    provider_place_id=location.provider_place_id,
                    source=LocationSource.GOOGLE_MAPS_URL,
                )
            except Exception:
                if not parsed.has_coordinates:
                    raise

        if parsed.has_coordinates:
            assert parsed.latitude is not None and parsed.longitude is not None
            location = location_from_coordinates(
                latitude=parsed.latitude,
                longitude=parsed.longitude,
                name=parsed.place_name,
            )
            return Location(
                id=location.id,
                name=location.name,
                latitude=location.latitude,
                longitude=location.longitude,
                address=location.address,
                provider=location.provider,
                provider_place_id=location.provider_place_id,
                source=LocationSource.GOOGLE_MAPS_URL,
            )

        raise ValidationAppError(
            "Could not safely resolve this Google Maps URL.",
            details={"url": url},
        )

    async def _upsert(self, location: Location) -> None:
        assert self._session is not None
        existing = await self._session.get(LocationModel, location.id)
        if existing is None and location.provider_place_id:
            result = await self._session.execute(
                select(LocationModel).where(
                    LocationModel.provider == location.provider.value,
                    LocationModel.provider_place_id == location.provider_place_id,
                )
            )
            existing = result.scalar_one_or_none()

        if existing is None:
            self._session.add(location_to_model(location))
        else:
            existing.name = location.name
            existing.latitude = location.latitude
            existing.longitude = location.longitude
            existing.address = location.address
            existing.provider = location.provider.value
            existing.provider_place_id = location.provider_place_id
            existing.source = location.source

        await self._session.commit()

    async def get_persisted(self, location_id) -> Location | None:
        if self._session is None:
            return None
        model = await self._session.get(LocationModel, location_id)
        if model is None:
            return None
        return location_from_model(model)
