"""Normalized weather domain models (Phase 8).

Provider-specific JSON never leaks past WeatherProvider adapters.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from datetime import date, datetime
from enum import StrEnum


class WeatherCondition(StrEnum):
    CLEAR = "CLEAR"
    PARTLY_CLOUDY = "PARTLY_CLOUDY"
    CLOUDY = "CLOUDY"
    RAIN = "RAIN"
    HEAVY_RAIN = "HEAVY_RAIN"
    STORM = "STORM"
    SNOW = "SNOW"
    FOG = "FOG"
    UNKNOWN = "UNKNOWN"


class OutdoorSuitabilityLabel(StrEnum):
    EXCELLENT = "EXCELLENT"
    GOOD = "GOOD"
    FAIR = "FAIR"
    POOR = "POOR"
    UNKNOWN = "UNKNOWN"


@dataclass(frozen=True, slots=True)
class WeatherSnapshot:
    latitude: float
    longitude: float
    timestamp: datetime
    temperature_c: float
    feels_like_c: float
    precipitation_probability: float  # 0–1
    precipitation_mm: float
    wind_speed_kmh: float
    weather_condition: WeatherCondition
    humidity: float | None
    provider: str
    retrieved_at: datetime
    is_demo: bool = False


@dataclass(frozen=True, slots=True)
class DailyWeatherSummary:
    date: date
    latitude: float
    longitude: float
    min_temperature_c: float
    max_temperature_c: float
    precipitation_probability: float
    dominant_condition: WeatherCondition
    outdoor_suitability: OutdoorSuitabilityLabel
    outdoor_suitability_score: float
    provider: str
    retrieved_at: datetime
    is_demo: bool = False


@dataclass(frozen=True, slots=True)
class WeatherForecast:
    """Shared forecast for a geographic area + date range."""

    latitude: float
    longitude: float
    start: datetime
    end: datetime
    hourly: tuple[WeatherSnapshot, ...]
    daily: tuple[DailyWeatherSummary, ...]
    provider: str
    retrieved_at: datetime
    available: bool = True
    reason: str | None = None
    is_demo: bool = False

    def snapshot_at(self, moment: datetime) -> WeatherSnapshot | None:
        if not self.hourly:
            return None
        # Nearest hour (deterministic).
        best = min(
            self.hourly,
            key=lambda s: abs((s.timestamp - moment).total_seconds()),
        )
        if abs((best.timestamp - moment).total_seconds()) > 90 * 60:
            return None
        return best

    def daily_for(self, day: date) -> DailyWeatherSummary | None:
        for item in self.daily:
            if item.date == day:
                return item
        return None


@dataclass(frozen=True, slots=True)
class WeatherScoreBreakdown:
    temperature: float
    feels_like: float
    rain: float
    wind: float
    condition: float
    indoor_outdoor_factor: float
    total: float
    weather_data_available: bool
    reasons: tuple[str, ...] = ()


@dataclass(frozen=True, slots=True)
class VisitScoreBreakdown:
    preference: float
    weather: float
    time_window: float
    comfort: float
    opening_hours: float
    total: float
    weather_data_available: bool
    reasons: tuple[str, ...] = ()


@dataclass(frozen=True, slots=True)
class BestVisitAlternative:
    start: datetime
    end: datetime
    score: float
    weather: WeatherSnapshot | None
    reasons: tuple[str, ...]


@dataclass(frozen=True, slots=True)
class BestVisitTime:
    place_id: str
    place_name: str
    recommended_start: datetime | None
    recommended_end: datetime | None
    score: float | None
    weather: WeatherSnapshot | None
    alternatives: tuple[BestVisitAlternative, ...]
    avoid: tuple[BestVisitAlternative, ...]
    reasons: tuple[str, ...]
    weather_data_available: bool
    confidence: str  # HIGH | MEDIUM | LOW | NONE


@dataclass(frozen=True, slots=True)
class WeatherAwareStopInfo:
    place_id: str
    place_name: str
    arrival: datetime
    departure: datetime
    visit_score: float | None
    weather_suitability: float | None
    weather: WeatherSnapshot | None
    reasons: tuple[str, ...]
    rescheduled: bool
    previous_arrival: datetime | None = None
    previous_departure: datetime | None = None
    best_time: BestVisitTime | None = None


@dataclass(frozen=True, slots=True)
class WeatherDayInfo:
    date: date
    summary: DailyWeatherSummary | None
    outdoor_suitability: OutdoorSuitabilityLabel
    day_score: float | None
    stops: tuple[WeatherAwareStopInfo, ...]


@dataclass(frozen=True, slots=True)
class WeatherStatus:
    available: bool
    provider: str | None
    forecast_range: str | None
    reason: str | None
    is_demo: bool
    retrieved_at: datetime | None


@dataclass(frozen=True, slots=True)
class WeatherAwareScheduleResult:
    """Phase 7 itinerary + Phase 8 weather intelligence."""

    plan: object  # TripPlanResult — kept loose to avoid circular import at type time
    itinerary: object  # ScheduledItinerary
    weather: WeatherStatus
    days: tuple[WeatherDayInfo, ...]
    best_times: tuple[BestVisitTime, ...]
    reschedule_count: int
    metadata: dict[str, str | int | float | bool] = field(default_factory=dict)
    message: str | None = None
    # Phase 11 presentation payload (coords + route geometry). Optional.
    map_itinerary: object | None = None
