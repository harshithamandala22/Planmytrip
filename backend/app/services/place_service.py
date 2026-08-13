"""Place search / resolve orchestration.

Flow:
  User input → PlaceProvider → Normalized Place → optional PlaceSelection
  (priority) → optional persistence.

The future optimization engine will consume `list[Place]` / `PlaceSelection`
from this layer without knowing the provider source.
"""

from __future__ import annotations

from sqlalchemy import select
from sqlalchemy.ext.asyncio import AsyncSession

from app.config import Settings, get_settings
from app.core.exceptions import ValidationAppError
from app.core.logging import get_logger
from app.db.mappers import place_from_model, place_to_model
from app.db.models.place import PlaceModel
from app.domain.enums import PlacePriority
from app.domain.geo import Coordinates
from app.domain.place import Place, PlaceSelection
from app.providers.places.base import PlaceProvider
from app.providers.places.maps_url import is_maps_url, parse_google_maps_url

logger = get_logger(__name__)


class PlaceService:
    def __init__(
        self,
        provider: PlaceProvider,
        session: AsyncSession | None = None,
        settings: Settings | None = None,
    ) -> None:
        self._provider = provider
        self._session = session
        self._settings = settings or get_settings()

    async def search(
        self,
        *,
        latitude: float,
        longitude: float,
        query: str | None = None,
        category: str | None = None,
        radius_meters: int | None = None,
        limit: int | None = None,
    ) -> list[Place]:
        radius = radius_meters if radius_meters is not None else self._settings.place_search_default_radius_meters
        result_limit = limit if limit is not None else self._settings.place_search_default_limit

        self._validate_search_params(latitude, longitude, radius, result_limit)

        places = await self._provider.search_places(
            location=Coordinates(latitude=latitude, longitude=longitude),
            query=query,
            category=category,
            radius_meters=radius,
            limit=result_limit,
        )

        logger.info(
            "places_searched",
            provider=self._provider.name,
            count=len(places),
            query=query,
            category=category,
            radius_meters=radius,
        )
        return places

    async def resolve(
        self,
        *,
        query: str | None = None,
        provider_place_id: str | None = None,
        latitude: float | None = None,
        longitude: float | None = None,
        near_latitude: float | None = None,
        near_longitude: float | None = None,
        priority: PlacePriority | None = None,
        persist: bool = True,
    ) -> PlaceSelection | Place:
        coordinates = None
        if latitude is not None or longitude is not None:
            if latitude is None or longitude is None:
                raise ValidationAppError(
                    "Both latitude and longitude are required when resolving by coordinates.",
                    details={"fields": ["latitude", "longitude"]},
                )
            self._validate_coordinates(latitude, longitude)
            coordinates = Coordinates(latitude=latitude, longitude=longitude)

        near = None
        if near_latitude is not None or near_longitude is not None:
            if near_latitude is None or near_longitude is None:
                raise ValidationAppError(
                    "Both near_latitude and near_longitude are required.",
                    details={"fields": ["near_latitude", "near_longitude"]},
                )
            self._validate_coordinates(near_latitude, near_longitude)
            near = Coordinates(latitude=near_latitude, longitude=near_longitude)

        resolved_query = query
        resolved_provider_id = provider_place_id

        if query and is_maps_url(query):
            parsed = parse_google_maps_url(query)
            if parsed.provider_place_id:
                resolved_provider_id = parsed.provider_place_id
                resolved_query = None
            elif parsed.has_coordinates:
                assert parsed.latitude is not None and parsed.longitude is not None
                coordinates = Coordinates(
                    latitude=parsed.latitude,
                    longitude=parsed.longitude,
                )
                resolved_query = parsed.place_name
            else:
                resolved_query = parsed.place_name

        place = await self._provider.resolve_place(
            query=resolved_query,
            provider_place_id=resolved_provider_id,
            coordinates=coordinates,
            near=near,
        )

        if persist and self._session is not None:
            await self._upsert(place)

        logger.info(
            "place_resolved",
            provider=self._provider.name,
            place_id=str(place.id),
            name=place.name,
            priority=priority.value if priority else None,
        )

        if priority is not None:
            return PlaceSelection(place=place, priority=priority)
        return place

    async def get_details(self, provider_place_id: str, *, persist: bool = False) -> Place:
        if not provider_place_id.strip():
            raise ValidationAppError(
                "provider_place_id must not be empty.",
                details={"field": "provider_place_id"},
            )
        place = await self._provider.get_place_details(provider_place_id)
        if persist and self._session is not None:
            await self._upsert(place)
        return place

    async def assign_priority(self, place: Place, priority: PlacePriority) -> PlaceSelection:
        """Attach a user/system priority classification without optimizing."""
        return PlaceSelection(place=place, priority=priority)

    def _validate_search_params(
        self,
        latitude: float,
        longitude: float,
        radius_meters: int,
        limit: int,
    ) -> None:
        self._validate_coordinates(latitude, longitude)
        if radius_meters <= 0:
            raise ValidationAppError(
                "radius must be a positive integer (meters).",
                details={"radius": radius_meters},
            )
        if radius_meters > self._settings.place_search_max_radius_meters:
            raise ValidationAppError(
                f"radius exceeds maximum of {self._settings.place_search_max_radius_meters} meters.",
                details={
                    "radius": radius_meters,
                    "max": self._settings.place_search_max_radius_meters,
                },
            )
        if limit <= 0:
            raise ValidationAppError("limit must be a positive integer.", details={"limit": limit})
        if limit > self._settings.place_search_max_limit:
            raise ValidationAppError(
                f"limit exceeds maximum of {self._settings.place_search_max_limit}.",
                details={"limit": limit, "max": self._settings.place_search_max_limit},
            )

    @staticmethod
    def _validate_coordinates(latitude: float, longitude: float) -> None:
        if not (-90 <= latitude <= 90):
            raise ValidationAppError(
                "latitude must be between -90 and 90.",
                details={"latitude": latitude},
            )
        if not (-180 <= longitude <= 180):
            raise ValidationAppError(
                "longitude must be between -180 and 180.",
                details={"longitude": longitude},
            )

    async def _upsert(self, place: Place) -> None:
        assert self._session is not None
        existing = await self._session.get(PlaceModel, place.id)
        if existing is None:
            result = await self._session.execute(
                select(PlaceModel).where(
                    PlaceModel.provider == place.provider.value,
                    PlaceModel.provider_place_id == place.provider_place_id,
                )
            )
            existing = result.scalar_one_or_none()

        if existing is None:
            self._session.add(place_to_model(place))
        else:
            existing.name = place.name
            existing.latitude = place.latitude
            existing.longitude = place.longitude
            existing.address = place.address
            existing.categories = list(place.categories)
            existing.rating = place.rating
            existing.popularity = place.popularity
            existing.price_level = place.price_level
            existing.estimated_visit_duration_minutes = place.estimated_visit_duration_minutes
            existing.indoor_outdoor = place.indoor_outdoor
            existing.accessibility = dict(place.accessibility)
            from app.db.mappers import opening_hours_to_storage

            existing.opening_hours = opening_hours_to_storage(place.opening_hours)
            existing.extra_metadata = dict(place.metadata)

        await self._session.commit()

    async def get_persisted(self, place_id) -> Place | None:
        if self._session is None:
            return None
        model = await self._session.get(PlaceModel, place_id)
        if model is None:
            return None
        return place_from_model(model)
