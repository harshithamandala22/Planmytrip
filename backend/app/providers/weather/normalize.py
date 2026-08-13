"""Normalize provider weather condition strings into domain enums."""

from __future__ import annotations

from app.domain.weather import WeatherCondition

_MAP: dict[str, WeatherCondition] = {
    "clear": WeatherCondition.CLEAR,
    "sunny": WeatherCondition.CLEAR,
    "partly cloudy": WeatherCondition.PARTLY_CLOUDY,
    "partly_cloudy": WeatherCondition.PARTLY_CLOUDY,
    "clouds": WeatherCondition.CLOUDY,
    "cloudy": WeatherCondition.CLOUDY,
    "overcast": WeatherCondition.CLOUDY,
    "rain": WeatherCondition.RAIN,
    "light rain": WeatherCondition.RAIN,
    "drizzle": WeatherCondition.RAIN,
    "moderate rain": WeatherCondition.RAIN,
    "heavy rain": WeatherCondition.HEAVY_RAIN,
    "extreme rain": WeatherCondition.HEAVY_RAIN,
    "thunderstorm": WeatherCondition.STORM,
    "storm": WeatherCondition.STORM,
    "snow": WeatherCondition.SNOW,
    "fog": WeatherCondition.FOG,
    "mist": WeatherCondition.FOG,
    "haze": WeatherCondition.FOG,
}


def normalize_condition(raw: str | None) -> WeatherCondition:
    if not raw:
        return WeatherCondition.UNKNOWN
    key = raw.strip().lower()
    if key in _MAP:
        return _MAP[key]
    # OpenWeather main groups
    if "thunder" in key:
        return WeatherCondition.STORM
    if "drizzle" in key or "rain" in key:
        return WeatherCondition.HEAVY_RAIN if "heavy" in key else WeatherCondition.RAIN
    if "snow" in key:
        return WeatherCondition.SNOW
    if "cloud" in key:
        return WeatherCondition.PARTLY_CLOUDY if "few" in key or "part" in key else WeatherCondition.CLOUDY
    if "clear" in key or "sun" in key:
        return WeatherCondition.CLEAR
    if "fog" in key or "mist" in key:
        return WeatherCondition.FOG
    return WeatherCondition.UNKNOWN
