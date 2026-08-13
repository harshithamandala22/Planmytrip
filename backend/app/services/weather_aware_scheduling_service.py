"""Phase 8: weather intelligence on top of Phase 7 schedules."""

from __future__ import annotations

from dataclasses import replace
from datetime import date, datetime

from app.algorithms.weather.best_time import BestTimeEngine
from app.algorithms.weather.rescheduler import apply_weather_intelligence
from app.algorithms.weather.suitability import ComfortThresholds, WeatherSuitabilityEngine
from app.algorithms.weather.visit_score import VisitScoreEngine, VisitScoreWeights
from app.config import Settings, get_settings
from app.core.exceptions import ProviderUnavailableError
from app.core.logging import get_logger
from app.domain.enums import PlacePriority
from app.domain.itinerary import ScheduledItinerary
from app.domain.multi_stop import MultiStopAlgorithmName, TourType
from app.domain.place import Place
from app.domain.planning import TripConstraints, TripObjective, TripPlanResult
from app.domain.weather import WeatherAwareScheduleResult, WeatherForecast, WeatherStatus
from app.providers.weather.base import WeatherProvider
from app.services.itinerary_scheduling_service import ItinerarySchedulingService
from app.services.map_itinerary_builder import build_map_itinerary

logger = get_logger(__name__)


class WeatherAwareSchedulingService:
    def __init__(
        self,
        *,
        scheduling: ItinerarySchedulingService,
        weather_provider: WeatherProvider,
        settings: Settings | None = None,
    ) -> None:
        self._scheduling = scheduling
        self._weather = weather_provider
        self._settings = settings or get_settings()
        self._suitability = WeatherSuitabilityEngine(
            ComfortThresholds(
                comfortable_min_c=self._settings.comfortable_min_temperature_c,
                comfortable_max_c=self._settings.comfortable_max_temperature_c,
                extreme_heat_c=self._settings.extreme_heat_threshold_c,
                extreme_cold_c=self._settings.extreme_cold_threshold_c,
            )
        )
        self._visit_score = VisitScoreEngine(
            self._suitability,
            VisitScoreWeights(
                preference=self._settings.visit_score_weight_preference,
                weather=self._settings.visit_score_weight_weather,
                time_window=self._settings.visit_score_weight_time_window,
                comfort=self._settings.visit_score_weight_comfort,
                opening_hours=self._settings.visit_score_weight_opening_hours,
            ),
        )
        self._best_time = BestTimeEngine(
            self._visit_score,
            step_minutes=self._settings.weather_candidate_step_minutes,
        )

    async def schedule_weather_aware(
        self,
        *,
        origin: str,
        must_visit: list[str] | None = None,
        nice_to_have: list[str] | None = None,
        discovered: list[str] | None = None,
        destination: str | None = None,
        accommodation: str | None = None,
        constraints: TripConstraints | None = None,
        objective: TripObjective | str = TripObjective.BALANCED,
        interests: list[str] | None = None,
        tour_type: TourType | str = TourType.OPEN,
        algorithm: MultiStopAlgorithmName | str = MultiStopAlgorithmName.AUTO,
        discover_additional: bool = False,
        start_date: date | str,
        end_date: date | str,
        day_start: str = "09:00",
        day_end: str = "20:00",
        return_to_accommodation: bool = False,
        meal_duration_minutes: dict[str, int] | None = None,
        meal_target_times: dict[str, str] | None = None,
        break_duration_minutes: int | None = None,
        break_every_minutes: int | None = None,
        preferred_hours: list[str] | None = None,
        avoided_hours: list[str] | None = None,
        avoided_hours_hard: bool = True,
        allow_wait_for_opening: bool = True,
        max_wait_minutes: float | None = None,
        max_daily_travel_time_minutes: float | None = None,
        max_daily_distance_km: float | None = None,
        max_attractions_per_day: int | None = None,
        min_attractions_per_day: int | None = None,
        rain_sensitivity: str | None = None,
        heat_sensitivity: str | None = None,
    ) -> WeatherAwareScheduleResult:
        """Run Phase 7 schedule, then attach weather intelligence."""
        cons = constraints or TripConstraints()
        plan, itinerary = await self._scheduling.schedule(
            origin=origin,
            must_visit=must_visit,
            nice_to_have=nice_to_have,
            discovered=discovered,
            destination=destination,
            accommodation=accommodation,
            constraints=cons,
            objective=objective,
            interests=interests,
            tour_type=tour_type,
            algorithm=algorithm,
            discover_additional=discover_additional,
            start_date=start_date,
            end_date=end_date,
            day_start=day_start,
            day_end=day_end,
            return_to_accommodation=return_to_accommodation,
            meal_duration_minutes=meal_duration_minutes,
            meal_target_times=meal_target_times,
            break_duration_minutes=break_duration_minutes,
            break_every_minutes=break_every_minutes,
            preferred_hours=preferred_hours,
            avoided_hours=avoided_hours,
            avoided_hours_hard=avoided_hours_hard,
            allow_wait_for_opening=allow_wait_for_opening,
            max_wait_minutes=max_wait_minutes,
            max_daily_travel_time_minutes=max_daily_travel_time_minutes,
            max_daily_distance_km=max_daily_distance_km,
            max_attractions_per_day=max_attractions_per_day,
            min_attractions_per_day=min_attractions_per_day,
        )

        places_by_id, priorities = await self._resolve_scheduled_places(
            plan, itinerary, origin
        )
        anchor = self._anchor_place(places_by_id, origin)
        forecast, status = await self._load_forecast(
            anchor, start_date=start_date, end_date=end_date
        )

        config = self._scheduling._build_config(  # noqa: SLF001
            start_date=start_date,
            end_date=end_date,
            day_start=day_start,
            day_end=day_end,
            accommodation_id=None,
            return_to_accommodation=return_to_accommodation,
            meal_duration_minutes=meal_duration_minutes,
            meal_target_times=meal_target_times,
            break_duration_minutes=break_duration_minutes,
            break_every_minutes=break_every_minutes,
            preferred_hours=list(preferred_hours or []),
            avoided_hours=list(avoided_hours or []),
            avoided_hours_hard=avoided_hours_hard,
            allow_wait_for_opening=allow_wait_for_opening,
            max_wait_minutes=max_wait_minutes,
            max_daily_travel_time_minutes=max_daily_travel_time_minutes,
            max_daily_distance_km=max_daily_distance_km,
            max_attractions_per_day=max_attractions_per_day,
            min_attractions_per_day=min_attractions_per_day,
            objective=TripObjective(str(objective).upper()),
            constraints=cons,
            rain_sensitivity_multiplier=self._sensitivity_multiplier(rain_sensitivity),
            heat_sensitivity_multiplier=self._sensitivity_multiplier(heat_sensitivity),
        )

        result = apply_weather_intelligence(
            plan=plan,
            itinerary=itinerary,
            places_by_id=places_by_id,
            priorities=priorities,
            forecast=forecast,
            weather_status=status,
            config=config,
            visit_score=self._visit_score,
            best_time=self._best_time,
            min_improvement=self._settings.min_weather_reschedule_improvement,
        )
        # Phase 11: presentation map model from authoritative itinerary + coords.
        scheduled = result.itinerary
        assert isinstance(scheduled, ScheduledItinerary)
        map_model = build_map_itinerary(
            scheduled,
            places_by_id,
            weather=result,
        )
        result = replace(result, map_itinerary=map_model)
        logger.info(
            "weather_aware_schedule",
            weather_available=status.available,
            reschedule_count=result.reschedule_count,
            provider=status.provider,
            map_markers=len(map_model.markers),
        )
        return result

    async def get_weather(
        self,
        *,
        latitude: float,
        longitude: float,
        start_date: date | str,
        end_date: date | str | None = None,
    ) -> WeatherForecast:
        sd = start_date if isinstance(start_date, date) else date.fromisoformat(str(start_date))
        ed = (
            end_date
            if isinstance(end_date, date)
            else date.fromisoformat(str(end_date))
            if end_date
            else sd
        )
        return await self._weather.get_forecast(
            latitude=latitude,
            longitude=longitude,
            start_date=sd,
            end_date=ed,
        )

    def _anchor_place(
        self, places_by_id: dict[str, Place], origin_ref: str
    ) -> Place | None:
        for place in places_by_id.values():
            if place.provider_place_id == origin_ref or str(place.id) == origin_ref:
                return place
        if places_by_id:
            return next(iter({str(p.id): p for p in places_by_id.values()}.values()))
        return None

    async def _load_forecast(
        self,
        anchor: Place | None,
        *,
        start_date: date | str,
        end_date: date | str,
    ) -> tuple[WeatherForecast | None, WeatherStatus]:
        sd = start_date if isinstance(start_date, date) else date.fromisoformat(str(start_date))
        ed = end_date if isinstance(end_date, date) else date.fromisoformat(str(end_date))
        if anchor is None:
            return None, WeatherStatus(
                available=False,
                provider=None,
                forecast_range=None,
                reason="No place available to anchor weather forecast.",
                is_demo=False,
                retrieved_at=None,
            )
        try:
            forecast = await self._weather.get_forecast(
                latitude=anchor.latitude,
                longitude=anchor.longitude,
                start_date=sd,
                end_date=ed,
            )
            return forecast, WeatherStatus(
                available=True,
                provider=forecast.provider,
                forecast_range=f"{sd.isoformat()}..{ed.isoformat()}",
                reason=None,
                is_demo=forecast.is_demo,
                retrieved_at=forecast.retrieved_at,
            )
        except ProviderUnavailableError as exc:
            logger.warning("weather_unavailable", error=exc.message)
            return None, WeatherStatus(
                available=False,
                provider=self._weather.name,
                forecast_range=f"{sd.isoformat()}..{ed.isoformat()}",
                reason=exc.message,
                is_demo=False,
                retrieved_at=datetime.utcnow(),
            )
        except Exception as exc:  # noqa: BLE001
            logger.warning("weather_unexpected_failure", error=str(exc))
            return None, WeatherStatus(
                available=False,
                provider=self._weather.name,
                forecast_range=f"{sd.isoformat()}..{ed.isoformat()}",
                reason="Weather provider unavailable",
                is_demo=False,
                retrieved_at=datetime.utcnow(),
            )

    def _sensitivity_multiplier(self, level: str | None) -> float:
        if not level:
            return self._settings.weather_sensitivity_medium
        key = level.strip().upper()
        if key == "LOW":
            return self._settings.weather_sensitivity_low
        if key == "HIGH":
            return self._settings.weather_sensitivity_high
        return self._settings.weather_sensitivity_medium

    async def _resolve_scheduled_places(
        self,
        plan: TripPlanResult,
        itinerary: ScheduledItinerary,
        origin_ref: str,
    ) -> tuple[dict[str, Place], dict[str, PlacePriority]]:
        refs = [origin_ref]
        for selected in plan.selection.selected:
            refs.append(selected.place_id)
        for day in itinerary.days:
            for stop in day.stops:
                refs.append(stop.place_id)

        places = await self._scheduling._route_optimization.resolve_places(  # noqa: SLF001
            [r for r in refs if r],
            min_places=1,
        )
        by_id: dict[str, Place] = {}
        for place in places:
            by_id[str(place.id)] = place
            by_id[place.provider_place_id] = place

        priorities = {s.place_id: s.priority for s in plan.selection.selected}
        return by_id, priorities
