"""Weather / weather-aware schedule API DTOs (Phase 8)."""

from __future__ import annotations

from pydantic import BaseModel, Field

from app.api.v1.schemas.map_itinerary import MapItineraryResponse
from app.api.v1.schemas.trips import TripScheduleRequest, TripScheduleResponse
from app.domain.map_itinerary import MapItinerary
from app.domain.planning import TripPlanResult
from app.domain.weather import WeatherAwareScheduleResult, WeatherForecast


class WeatherQueryParams(BaseModel):
    latitude: float = Field(..., ge=-90, le=90)
    longitude: float = Field(..., ge=-180, le=180)
    start_date: str
    end_date: str | None = None


class WeatherSnapshotResponse(BaseModel):
    timestamp: str
    temperature_c: float
    feels_like_c: float
    precipitation_probability: float
    precipitation_mm: float
    wind_speed_kmh: float
    weather_condition: str
    humidity: float | None = None


class DailyWeatherResponse(BaseModel):
    date: str
    min_temperature_c: float
    max_temperature_c: float
    precipitation_probability: float
    dominant_condition: str
    outdoor_suitability: str
    outdoor_suitability_score: float


class WeatherForecastResponse(BaseModel):
    available: bool
    provider: str
    is_demo: bool
    latitude: float
    longitude: float
    retrieved_at: str
    forecast_range: str
    hourly: list[WeatherSnapshotResponse]
    daily: list[DailyWeatherResponse]
    reason: str | None = None

    @classmethod
    def from_forecast(cls, forecast: WeatherForecast) -> WeatherForecastResponse:
        return cls(
            available=forecast.available,
            provider=forecast.provider,
            is_demo=forecast.is_demo,
            latitude=forecast.latitude,
            longitude=forecast.longitude,
            retrieved_at=forecast.retrieved_at.isoformat(timespec="seconds"),
            forecast_range=f"{forecast.start.date().isoformat()}..{forecast.end.date().isoformat()}",
            hourly=[
                WeatherSnapshotResponse(
                    timestamp=h.timestamp.isoformat(timespec="minutes"),
                    temperature_c=h.temperature_c,
                    feels_like_c=h.feels_like_c,
                    precipitation_probability=h.precipitation_probability,
                    precipitation_mm=h.precipitation_mm,
                    wind_speed_kmh=h.wind_speed_kmh,
                    weather_condition=h.weather_condition.value,
                    humidity=h.humidity,
                )
                for h in forecast.hourly
            ],
            daily=[
                DailyWeatherResponse(
                    date=d.date.isoformat(),
                    min_temperature_c=d.min_temperature_c,
                    max_temperature_c=d.max_temperature_c,
                    precipitation_probability=d.precipitation_probability,
                    dominant_condition=d.dominant_condition.value,
                    outdoor_suitability=d.outdoor_suitability.value,
                    outdoor_suitability_score=d.outdoor_suitability_score,
                )
                for d in forecast.daily
            ],
            reason=forecast.reason,
        )


class BestVisitTimeResponse(BaseModel):
    place_id: str
    place_name: str
    recommended_start: str | None
    recommended_end: str | None
    score: float | None
    weather: WeatherSnapshotResponse | None
    alternatives: list[dict[str, object]]
    avoid: list[dict[str, object]]
    reasons: list[str]
    weather_data_available: bool
    confidence: str


class WeatherStopResponse(BaseModel):
    place_id: str
    place_name: str
    arrival: str
    departure: str
    visit_score: float | None
    weather_suitability: float | None
    weather: WeatherSnapshotResponse | None
    reasons: list[str]
    rescheduled: bool
    previous_arrival: str | None = None
    previous_departure: str | None = None


class WeatherDayResponse(BaseModel):
    date: str
    outdoor_suitability: str
    day_score: float | None
    min_temperature_c: float | None = None
    max_temperature_c: float | None = None
    precipitation_probability: float | None = None
    dominant_condition: str | None = None
    stops: list[WeatherStopResponse]


class WeatherStatusResponse(BaseModel):
    available: bool
    provider: str | None
    forecast_range: str | None
    reason: str | None
    is_demo: bool
    retrieved_at: str | None


class WeatherAwareScheduleResponse(BaseModel):
    feasible: bool
    schedule: TripScheduleResponse
    weather: WeatherStatusResponse
    weather_days: list[WeatherDayResponse]
    best_times: list[BestVisitTimeResponse]
    reschedule_count: int
    metadata: dict[str, str | int | float | bool] = Field(default_factory=dict)
    message: str | None = None
    explanation: dict[str, object] | None = Field(
        default=None,
        description="Optional Phase 10 structured explanation (never alters the plan).",
    )
    map: MapItineraryResponse | None = Field(
        default=None,
        description="Phase 11 map markers/segments built from the scheduled itinerary.",
    )

    @classmethod
    def from_result(
        cls,
        result: WeatherAwareScheduleResult,
        *,
        preference_metadata: dict[str, object] | None = None,
        explanation: dict[str, object] | None = None,
    ) -> WeatherAwareScheduleResponse:
        from app.domain.itinerary import ScheduledItinerary

        plan = result.plan
        itinerary = result.itinerary
        assert isinstance(plan, TripPlanResult)
        assert isinstance(itinerary, ScheduledItinerary)
        map_payload = None
        if isinstance(result.map_itinerary, MapItinerary):
            map_payload = MapItineraryResponse.from_domain(result.map_itinerary)

        def snap(w) -> WeatherSnapshotResponse | None:
            if w is None:
                return None
            return WeatherSnapshotResponse(
                timestamp=w.timestamp.isoformat(timespec="minutes"),
                temperature_c=w.temperature_c,
                feels_like_c=w.feels_like_c,
                precipitation_probability=w.precipitation_probability,
                precipitation_mm=w.precipitation_mm,
                wind_speed_kmh=w.wind_speed_kmh,
                weather_condition=w.weather_condition.value,
                humidity=w.humidity,
            )

        def alt_list(items) -> list[dict[str, object]]:
            return [
                {
                    "start": a.start.isoformat(timespec="minutes"),
                    "end": a.end.isoformat(timespec="minutes"),
                    "score": a.score,
                    "reasons": list(a.reasons),
                }
                for a in items
            ]

        return cls(
            feasible=itinerary.feasible,
            schedule=TripScheduleResponse.from_results(
                plan, itinerary, preference_metadata=preference_metadata
            ),
            weather=WeatherStatusResponse(
                available=result.weather.available,
                provider=result.weather.provider,
                forecast_range=result.weather.forecast_range,
                reason=result.weather.reason,
                is_demo=result.weather.is_demo,
                retrieved_at=(
                    result.weather.retrieved_at.isoformat(timespec="seconds")
                    if result.weather.retrieved_at
                    else None
                ),
            ),
            weather_days=[
                WeatherDayResponse(
                    date=d.date.isoformat(),
                    outdoor_suitability=d.outdoor_suitability.value,
                    day_score=d.day_score,
                    min_temperature_c=d.summary.min_temperature_c if d.summary else None,
                    max_temperature_c=d.summary.max_temperature_c if d.summary else None,
                    precipitation_probability=(
                        d.summary.precipitation_probability if d.summary else None
                    ),
                    dominant_condition=(
                        d.summary.dominant_condition.value if d.summary else None
                    ),
                    stops=[
                        WeatherStopResponse(
                            place_id=s.place_id,
                            place_name=s.place_name,
                            arrival=s.arrival.isoformat(timespec="minutes"),
                            departure=s.departure.isoformat(timespec="minutes"),
                            visit_score=s.visit_score,
                            weather_suitability=s.weather_suitability,
                            weather=snap(s.weather),
                            reasons=list(s.reasons),
                            rescheduled=s.rescheduled,
                            previous_arrival=(
                                s.previous_arrival.isoformat(timespec="minutes")
                                if s.previous_arrival
                                else None
                            ),
                            previous_departure=(
                                s.previous_departure.isoformat(timespec="minutes")
                                if s.previous_departure
                                else None
                            ),
                        )
                        for s in d.stops
                    ],
                )
                for d in result.days
            ],
            best_times=[
                BestVisitTimeResponse(
                    place_id=b.place_id,
                    place_name=b.place_name,
                    recommended_start=(
                        b.recommended_start.isoformat(timespec="minutes")
                        if b.recommended_start
                        else None
                    ),
                    recommended_end=(
                        b.recommended_end.isoformat(timespec="minutes")
                        if b.recommended_end
                        else None
                    ),
                    score=b.score,
                    weather=snap(b.weather),
                    alternatives=alt_list(b.alternatives),
                    avoid=alt_list(b.avoid),
                    reasons=list(b.reasons),
                    weather_data_available=b.weather_data_available,
                    confidence=b.confidence,
                )
                for b in result.best_times
            ],
            reschedule_count=result.reschedule_count,
            metadata=dict(result.metadata),
            message=result.message,
            explanation=explanation,
            map=map_payload,
        )


# Re-export request alias for endpoint typing convenience
WeatherAwareScheduleRequest = TripScheduleRequest
