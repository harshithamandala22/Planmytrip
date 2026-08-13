"""OpenWeather One Call / forecast adapter with caching.

Normalizes responses into domain WeatherForecast. Never logs API keys.
Missing credentials or HTTP failures raise ProviderUnavailableError so the
service layer can degrade gracefully to Phase 7 schedules.
"""

from __future__ import annotations

import hashlib
import json
from datetime import UTC, date, datetime
from typing import Any

import httpx

from app.core.cache import cache_get, cache_set
from app.core.exceptions import ProviderUnavailableError, RateLimitedError
from app.core.logging import get_logger
from app.domain.weather import (
    DailyWeatherSummary,
    OutdoorSuitabilityLabel,
    WeatherCondition,
    WeatherForecast,
    WeatherSnapshot,
)
from app.providers.http_retry import request_with_retries
from app.providers.weather.normalize import normalize_condition

logger = get_logger(__name__)

# OpenWeather 5-day / 3-hour forecast (free tier friendly).
_FORECAST_URL = "https://api.openweathermap.org/data/2.5/forecast"


class OpenWeatherProvider:
    def __init__(
        self,
        *,
        api_key: str | None,
        timeout_seconds: float = 5.0,
        cache_ttl_seconds: int = 1800,
        max_retries: int = 2,
        http_client: httpx.AsyncClient | None = None,
    ) -> None:
        self._api_key = api_key.strip() if api_key else None
        self._timeout_seconds = timeout_seconds
        self._cache_ttl_seconds = cache_ttl_seconds
        self._max_retries = max_retries
        self._http_client = http_client

    @property
    def name(self) -> str:
        return "openweather"

    @property
    def is_demo(self) -> bool:
        return False

    async def get_forecast(
        self,
        *,
        latitude: float,
        longitude: float,
        start_date: date,
        end_date: date,
    ) -> WeatherForecast:
        self._ensure_ready()
        lat = round(latitude, 3)
        lon = round(longitude, 3)
        cache_key = _cache_key(lat, lon, start_date, end_date, self.name)
        cached = await cache_get(cache_key)
        if cached:
            return _forecast_from_cache_json(cached)

        params: dict[str, str | float] = {
            "lat": lat,
            "lon": lon,
            "units": "metric",
            "appid": self._api_key or "",
        }
        async def send() -> httpx.Response:
            client = self._http_client or httpx.AsyncClient(timeout=self._timeout_seconds)
            owns = self._http_client is None
            try:
                return await client.get(_FORECAST_URL, params=params)
            finally:
                if owns:
                    await client.aclose()

        try:
            response = await request_with_retries(
                send, max_attempts=1 + max(0, self._max_retries)
            )
        except httpx.TimeoutException as exc:
            raise ProviderUnavailableError(
                "Weather provider timed out.",
                details={"provider": self.name},
            ) from exc
        except httpx.HTTPError as exc:
            raise ProviderUnavailableError(
                "Weather provider request failed.",
                details={"provider": self.name},
            ) from exc

        if response.status_code == 401:
            raise ProviderUnavailableError(
                "Weather provider rejected the API key.",
                details={"provider": self.name, "status": 401},
            )
        if response.status_code == 429:
            raise RateLimitedError(
                "Weather provider rate limit exceeded. Please retry shortly.",
                details={"provider": self.name, "status": 429},
            )
        if response.status_code >= 400:
            raise ProviderUnavailableError(
                "Weather provider returned an error.",
                details={"provider": self.name, "status": response.status_code},
            )

        try:
            payload = response.json()
        except json.JSONDecodeError as exc:
            raise ProviderUnavailableError(
                "Weather provider returned malformed JSON.",
                details={"provider": self.name},
            ) from exc

        forecast = self._normalize(payload, lat=lat, lon=lon, start_date=start_date, end_date=end_date)
        await cache_set(
            cache_key,
            _forecast_to_cache_json(forecast),
            ttl_seconds=self._cache_ttl_seconds,
        )
        return forecast

    def _ensure_ready(self) -> None:
        if not self._api_key:
            raise ProviderUnavailableError(
                "Weather API key is not configured.",
                details={"provider": self.name, "env": "WEATHER_API_KEY"},
            )

    def _normalize(
        self,
        payload: dict[str, Any],
        *,
        lat: float,
        lon: float,
        start_date: date,
        end_date: date,
    ) -> WeatherForecast:
        retrieved = datetime.now(UTC).replace(tzinfo=None)
        items = payload.get("list")
        if not isinstance(items, list) or not items:
            raise ProviderUnavailableError(
                "Weather provider returned an empty forecast.",
                details={"provider": self.name},
            )

        hourly: list[WeatherSnapshot] = []
        by_day: dict[date, list[WeatherSnapshot]] = {}

        for item in items:
            if not isinstance(item, dict):
                continue
            ts_raw = item.get("dt")
            if not isinstance(ts_raw, (int, float)):
                continue
            moment = datetime.fromtimestamp(int(ts_raw), tz=UTC).replace(tzinfo=None)
            if moment.date() < start_date or moment.date() > end_date:
                continue
            main_obj = item.get("main")
            wind_obj = item.get("wind")
            rain_obj = item.get("rain")
            main: dict[str, Any] = main_obj if isinstance(main_obj, dict) else {}
            wind: dict[str, Any] = wind_obj if isinstance(wind_obj, dict) else {}
            rain: dict[str, Any] = rain_obj if isinstance(rain_obj, dict) else {}
            weather_list = item.get("weather") if isinstance(item.get("weather"), list) else []
            weather0: dict[str, Any] = (
                weather_list[0]
                if weather_list and isinstance(weather_list[0], dict)
                else {}
            )
            pop = float(item.get("pop") or 0.0)
            temp = float(main.get("temp") or 0.0)
            feels = float(main.get("feels_like") or temp)
            precip = float(rain.get("3h") or rain.get("1h") or 0.0)
            wind_ms = float(wind.get("speed") or 0.0)
            condition = normalize_condition(
                str(weather0.get("main") or weather0.get("description") or "")
            )
            humidity = main.get("humidity")
            snap = WeatherSnapshot(
                latitude=lat,
                longitude=lon,
                timestamp=moment,
                temperature_c=round(temp, 1),
                feels_like_c=round(feels, 1),
                precipitation_probability=max(0.0, min(1.0, pop)),
                precipitation_mm=max(0.0, precip),
                wind_speed_kmh=round(wind_ms * 3.6, 1),
                weather_condition=condition,
                humidity=float(humidity) if humidity is not None else None,
                provider=self.name,
                retrieved_at=retrieved,
                is_demo=False,
            )
            hourly.append(snap)
            by_day.setdefault(moment.date(), []).append(snap)

        daily = tuple(_daily_from_snaps(day, snaps, lat, lon, retrieved) for day, snaps in sorted(by_day.items()))
        if not hourly:
            raise ProviderUnavailableError(
                "No forecast hours within the requested date range.",
                details={"provider": self.name},
            )

        return WeatherForecast(
            latitude=lat,
            longitude=lon,
            start=datetime.combine(start_date, datetime.min.time()),
            end=datetime.combine(end_date, datetime.min.time()).replace(hour=23, minute=59),
            hourly=tuple(hourly),
            daily=daily,
            provider=self.name,
            retrieved_at=retrieved,
            available=True,
            is_demo=False,
        )


def _daily_from_snaps(
    day: date,
    snaps: list[WeatherSnapshot],
    lat: float,
    lon: float,
    retrieved: datetime,
) -> DailyWeatherSummary:
    temps = [s.temperature_c for s in snaps]
    rains = [s.precipitation_probability for s in snaps]
    conditions = [s.weather_condition for s in snaps]
    dominant = max(set(conditions), key=conditions.count)
    max_rain = max(rains) if rains else 0.0
    max_temp = max(temps) if temps else 0.0
    score = max(0.0, min(1.0, 1.0 - max_rain * 0.7 - max(0.0, max_temp - 34) * 0.04))
    return DailyWeatherSummary(
        date=day,
        latitude=lat,
        longitude=lon,
        min_temperature_c=min(temps) if temps else 0.0,
        max_temperature_c=max_temp,
        precipitation_probability=max_rain,
        dominant_condition=dominant,
        outdoor_suitability=_label(score),
        outdoor_suitability_score=round(score, 3),
        provider=snaps[0].provider if snaps else "openweather",
        retrieved_at=retrieved,
        is_demo=False,
    )


def _label(score: float) -> OutdoorSuitabilityLabel:
    if score >= 0.85:
        return OutdoorSuitabilityLabel.EXCELLENT
    if score >= 0.65:
        return OutdoorSuitabilityLabel.GOOD
    if score >= 0.4:
        return OutdoorSuitabilityLabel.FAIR
    return OutdoorSuitabilityLabel.POOR


def _cache_key(lat: float, lon: float, start: date, end: date, provider: str) -> str:
    raw = f"{provider}:{lat}:{lon}:{start.isoformat()}:{end.isoformat()}"
    digest = hashlib.sha256(raw.encode()).hexdigest()[:24]
    return f"weather:{provider}:{digest}"


def _forecast_to_cache_json(forecast: WeatherForecast) -> str:
    payload = {
        "latitude": forecast.latitude,
        "longitude": forecast.longitude,
        "start": forecast.start.isoformat(),
        "end": forecast.end.isoformat(),
        "provider": forecast.provider,
        "retrieved_at": forecast.retrieved_at.isoformat(),
        "available": forecast.available,
        "is_demo": forecast.is_demo,
        "hourly": [
            {
                "timestamp": h.timestamp.isoformat(),
                "temperature_c": h.temperature_c,
                "feels_like_c": h.feels_like_c,
                "precipitation_probability": h.precipitation_probability,
                "precipitation_mm": h.precipitation_mm,
                "wind_speed_kmh": h.wind_speed_kmh,
                "weather_condition": h.weather_condition.value,
                "humidity": h.humidity,
            }
            for h in forecast.hourly
        ],
        "daily": [
            {
                "date": d.date.isoformat(),
                "min_temperature_c": d.min_temperature_c,
                "max_temperature_c": d.max_temperature_c,
                "precipitation_probability": d.precipitation_probability,
                "dominant_condition": d.dominant_condition.value,
                "outdoor_suitability": d.outdoor_suitability.value,
                "outdoor_suitability_score": d.outdoor_suitability_score,
            }
            for d in forecast.daily
        ],
    }
    return json.dumps(payload)


def _forecast_from_cache_json(raw: str) -> WeatherForecast:
    data = json.loads(raw)
    retrieved = datetime.fromisoformat(data["retrieved_at"])
    lat = float(data["latitude"])
    lon = float(data["longitude"])
    hourly = tuple(
        WeatherSnapshot(
            latitude=lat,
            longitude=lon,
            timestamp=datetime.fromisoformat(h["timestamp"]),
            temperature_c=float(h["temperature_c"]),
            feels_like_c=float(h["feels_like_c"]),
            precipitation_probability=float(h["precipitation_probability"]),
            precipitation_mm=float(h["precipitation_mm"]),
            wind_speed_kmh=float(h["wind_speed_kmh"]),
            weather_condition=WeatherCondition(h["weather_condition"]),
            humidity=h.get("humidity"),
            provider=data["provider"],
            retrieved_at=retrieved,
            is_demo=bool(data.get("is_demo")),
        )
        for h in data.get("hourly", [])
    )
    daily = tuple(
        DailyWeatherSummary(
            date=date.fromisoformat(d["date"]),
            latitude=lat,
            longitude=lon,
            min_temperature_c=float(d["min_temperature_c"]),
            max_temperature_c=float(d["max_temperature_c"]),
            precipitation_probability=float(d["precipitation_probability"]),
            dominant_condition=WeatherCondition(d["dominant_condition"]),
            outdoor_suitability=OutdoorSuitabilityLabel(d["outdoor_suitability"]),
            outdoor_suitability_score=float(d["outdoor_suitability_score"]),
            provider=data["provider"],
            retrieved_at=retrieved,
            is_demo=bool(data.get("is_demo")),
        )
        for d in data.get("daily", [])
    )
    return WeatherForecast(
        latitude=lat,
        longitude=lon,
        start=datetime.fromisoformat(data["start"]),
        end=datetime.fromisoformat(data["end"]),
        hourly=hourly,
        daily=daily,
        provider=data["provider"],
        retrieved_at=retrieved,
        available=bool(data.get("available", True)),
        is_demo=bool(data.get("is_demo")),
    )
