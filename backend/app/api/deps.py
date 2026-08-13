"""FastAPI dependency providers."""

from __future__ import annotations

from collections.abc import AsyncGenerator

from fastapi import Depends
from sqlalchemy.ext.asyncio import AsyncSession

from app.config import get_settings
from app.db.session import get_db_session
from app.providers.llm import LLMProvider, get_llm_provider
from app.providers.places import PlaceProvider, get_place_provider
from app.providers.routes import RouteProvider, get_route_provider
from app.providers.weather import WeatherProvider, get_weather_provider
from app.services.itinerary_explanation_service import ItineraryExplanationService
from app.services.itinerary_scheduling_service import ItinerarySchedulingService
from app.services.location_service import LocationService
from app.services.place_service import PlaceService
from app.services.preference_extraction_service import PreferenceExtractionService
from app.services.route_optimization_service import RouteOptimizationService
from app.services.trip_planning_service import TripPlanningService
from app.services.weather_aware_scheduling_service import WeatherAwareSchedulingService


async def get_place_provider_dep() -> PlaceProvider:
    return get_place_provider()


async def get_route_provider_dep() -> RouteProvider:
    return get_route_provider()


async def get_location_service(
    session: AsyncSession = Depends(get_db_session),
    provider: PlaceProvider = Depends(get_place_provider_dep),
) -> AsyncGenerator[LocationService, None]:
    yield LocationService(provider=provider, session=session)


async def get_place_service(
    session: AsyncSession = Depends(get_db_session),
    provider: PlaceProvider = Depends(get_place_provider_dep),
) -> AsyncGenerator[PlaceService, None]:
    yield PlaceService(provider=provider, session=session)


async def get_route_optimization_service(
    place_provider: PlaceProvider = Depends(get_place_provider_dep),
    route_provider: RouteProvider = Depends(get_route_provider_dep),
) -> AsyncGenerator[RouteOptimizationService, None]:
    yield RouteOptimizationService(
        place_provider=place_provider,
        route_provider=route_provider,
        settings=get_settings(),
    )


async def get_trip_planning_service(
    place_provider: PlaceProvider = Depends(get_place_provider_dep),
    route_provider: RouteProvider = Depends(get_route_provider_dep),
    route_optimization: RouteOptimizationService = Depends(get_route_optimization_service),
) -> AsyncGenerator[TripPlanningService, None]:
    yield TripPlanningService(
        place_provider=place_provider,
        route_provider=route_provider,
        route_optimization=route_optimization,
        settings=get_settings(),
    )


async def get_itinerary_scheduling_service(
    planning: TripPlanningService = Depends(get_trip_planning_service),
    route_optimization: RouteOptimizationService = Depends(get_route_optimization_service),
    route_provider: RouteProvider = Depends(get_route_provider_dep),
) -> AsyncGenerator[ItinerarySchedulingService, None]:
    yield ItinerarySchedulingService(
        planning=planning,
        route_optimization=route_optimization,
        route_provider=route_provider,
        settings=get_settings(),
    )


async def get_weather_provider_dep() -> WeatherProvider:
    return get_weather_provider()


async def get_llm_provider_dep() -> LLMProvider:
    return get_llm_provider()


async def get_preference_extraction_service(
    llm: LLMProvider = Depends(get_llm_provider_dep),
) -> PreferenceExtractionService:
    return PreferenceExtractionService(llm=llm, settings=get_settings())


async def get_itinerary_explanation_service(
    llm: LLMProvider = Depends(get_llm_provider_dep),
) -> ItineraryExplanationService:
    return ItineraryExplanationService(llm=llm, settings=get_settings())


async def get_weather_aware_scheduling_service(
    scheduling: ItinerarySchedulingService = Depends(get_itinerary_scheduling_service),
    weather_provider: WeatherProvider = Depends(get_weather_provider_dep),
) -> AsyncGenerator[WeatherAwareSchedulingService, None]:
    yield WeatherAwareSchedulingService(
        scheduling=scheduling,
        weather_provider=weather_provider,
        settings=get_settings(),
    )
