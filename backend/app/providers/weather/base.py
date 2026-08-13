"""WeatherProvider interface — normalized forecasts only."""

from __future__ import annotations

from datetime import date
from typing import Protocol, runtime_checkable

from app.domain.weather import WeatherForecast


@runtime_checkable
class WeatherProvider(Protocol):
    @property
    def name(self) -> str:
        ...

    @property
    def is_demo(self) -> bool:
        ...

    async def get_forecast(
        self,
        *,
        latitude: float,
        longitude: float,
        start_date: date,
        end_date: date,
    ) -> WeatherForecast:
        """Return hourly + daily forecast for the date range (inclusive)."""
        ...
