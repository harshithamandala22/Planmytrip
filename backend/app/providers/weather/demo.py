"""Deterministic demo weather — no external credentials required."""

from __future__ import annotations

from datetime import UTC, date, datetime, timedelta

from app.domain.weather import (
    DailyWeatherSummary,
    OutdoorSuitabilityLabel,
    WeatherCondition,
    WeatherForecast,
    WeatherSnapshot,
)


def _clamp(value: float, lo: float, hi: float) -> float:
    return max(lo, min(hi, value))


class DemoWeatherProvider:
    """Synthetic but deterministic hourly weather for demos/tests."""

    @property
    def name(self) -> str:
        return "demo"

    @property
    def is_demo(self) -> bool:
        return True

    async def get_forecast(
        self,
        *,
        latitude: float,
        longitude: float,
        start_date: date,
        end_date: date,
    ) -> WeatherForecast:
        retrieved = datetime.now(UTC).replace(tzinfo=None)
        # Seed from rounded coords + start date for stability.
        seed = int(abs(latitude) * 1000) + int(abs(longitude) * 1000) + start_date.toordinal()

        hourly: list[WeatherSnapshot] = []
        daily: list[DailyWeatherSummary] = []
        day = start_date
        while day <= end_date:
            day_temps: list[float] = []
            day_rain: list[float] = []
            conditions: list[WeatherCondition] = []
            for hour in range(6, 22):  # daytime focus + evenings
                moment = datetime.combine(day, datetime.min.time()).replace(hour=hour)
                temp, feels, rain_p, precip, wind, condition = _synthetic_hour(
                    seed=seed, day=day, hour=hour
                )
                day_temps.append(temp)
                day_rain.append(rain_p)
                conditions.append(condition)
                hourly.append(
                    WeatherSnapshot(
                        latitude=round(latitude, 4),
                        longitude=round(longitude, 4),
                        timestamp=moment,
                        temperature_c=temp,
                        feels_like_c=feels,
                        precipitation_probability=rain_p,
                        precipitation_mm=precip,
                        wind_speed_kmh=wind,
                        weather_condition=condition,
                        humidity=_clamp(55 + (hour - 12) * 1.5, 35, 90),
                        provider="demo",
                        retrieved_at=retrieved,
                        is_demo=True,
                    )
                )
            dominant = max(set(conditions), key=conditions.count)
            max_rain = max(day_rain) if day_rain else 0.0
            outdoor_score = _clamp(1.0 - max_rain * 0.7 - max(0.0, max(day_temps) - 34) * 0.04, 0, 1)
            daily.append(
                DailyWeatherSummary(
                    date=day,
                    latitude=round(latitude, 4),
                    longitude=round(longitude, 4),
                    min_temperature_c=min(day_temps) if day_temps else 28.0,
                    max_temperature_c=max(day_temps) if day_temps else 34.0,
                    precipitation_probability=max_rain,
                    dominant_condition=dominant,
                    outdoor_suitability=_label(outdoor_score),
                    outdoor_suitability_score=round(outdoor_score, 3),
                    provider="demo",
                    retrieved_at=retrieved,
                    is_demo=True,
                )
            )
            day += timedelta(days=1)

        start_dt = datetime.combine(start_date, datetime.min.time())
        end_dt = datetime.combine(end_date, datetime.min.time()).replace(hour=23, minute=59)
        return WeatherForecast(
            latitude=round(latitude, 4),
            longitude=round(longitude, 4),
            start=start_dt,
            end=end_dt,
            hourly=tuple(hourly),
            daily=tuple(daily),
            provider="demo",
            retrieved_at=retrieved,
            available=True,
            reason=None,
            is_demo=True,
        )


def _synthetic_hour(
    *, seed: int, day: date, hour: int
) -> tuple[float, float, float, float, float, WeatherCondition]:
    """Return temp, feels_like, rain_prob, precip_mm, wind, condition."""
    day_offset = (day.toordinal() + seed) % 5
    # Diurnal curve peaking mid-afternoon.
    base = 28.0 + day_offset * 0.4
    temp = base + max(0, (hour - 7)) * 0.7 - max(0, hour - 15) * 1.1
    temp = round(temp, 1)
    feels = round(temp + (2.0 if hour >= 12 else 0.5) + day_offset * 0.3, 1)

    # Higher rain chance late afternoon on some seeded days.
    rain_p = 0.08 + (0.05 if hour >= 16 else 0.0)
    if day_offset == 2 and 13 <= hour <= 16:
        rain_p = 0.55
    if day_offset == 4 and hour >= 15:
        rain_p = 0.75
    rain_p = round(_clamp(rain_p, 0.0, 0.95), 2)
    precip = round(rain_p * (4.0 if rain_p > 0.5 else 0.5), 2)
    wind = round(8.0 + (hour % 5) + (3.0 if hour >= 16 else 0.0), 1)

    if rain_p >= 0.7:
        condition = WeatherCondition.HEAVY_RAIN
    elif rain_p >= 0.45:
        condition = WeatherCondition.RAIN
    elif hour >= 16:
        condition = WeatherCondition.PARTLY_CLOUDY
    elif hour <= 9:
        condition = WeatherCondition.CLEAR
    else:
        condition = WeatherCondition.CLEAR

    return temp, feels, rain_p, precip, wind, condition


def _label(score: float) -> OutdoorSuitabilityLabel:
    if score >= 0.85:
        return OutdoorSuitabilityLabel.EXCELLENT
    if score >= 0.65:
        return OutdoorSuitabilityLabel.GOOD
    if score >= 0.4:
        return OutdoorSuitabilityLabel.FAIR
    return OutdoorSuitabilityLabel.POOR
