"""WeatherProvider interface + Demo/OpenWeather adapters (Phase 8)."""

from app.providers.weather.base import WeatherProvider
from app.providers.weather.factory import (
    create_weather_provider,
    get_weather_provider,
    reset_weather_provider_cache,
)

__all__ = [
    "WeatherProvider",
    "create_weather_provider",
    "get_weather_provider",
    "reset_weather_provider_cache",
]
