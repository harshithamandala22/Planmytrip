from __future__ import annotations

from datetime import date, datetime, time

import pytest

from app.algorithms.weather.best_time import BestTimeEngine
from app.algorithms.weather.suitability import ComfortThresholds, WeatherSuitabilityEngine
from app.algorithms.weather.visit_score import (
    VisitScoreContext,
    VisitScoreEngine,
    VisitScoreWeights,
)
from app.domain.enums import PlacePriority
from app.domain.itinerary import TimeWindow
from app.domain.opening_hours import DayOfWeek, OpeningHours, TimePeriod
from app.domain.weather import WeatherCondition, WeatherForecast, WeatherSnapshot
from app.providers.places.demo_data import DEMO_PLACES
from app.providers.weather.demo import DemoWeatherProvider


def _engines():
    suit = WeatherSuitabilityEngine(
        ComfortThresholds(18, 32, 38, 5)
    )
    visit = VisitScoreEngine(
        suit,
        VisitScoreWeights(0.2, 0.35, 0.2, 0.15, 0.1),
    )
    best = BestTimeEngine(visit, step_minutes=60)
    return visit, best


def _place(key: str):
    for p in DEMO_PLACES:
        if key in p.provider_place_id:
            return p
    raise AssertionError(key)


@pytest.mark.asyncio
async def test_best_time_respects_opening_hours() -> None:
    _, best = _engines()
    museum = _place("government-museum")
    # closes 17:00
    forecast = await DemoWeatherProvider().get_forecast(
        latitude=13.08, longitude=80.27, start_date=date(2026, 8, 15), end_date=date(2026, 8, 15)
    )
    result = best.recommend(
        museum,
        days=[date(2026, 8, 15)],
        day_start=time(9, 0),
        day_end=time(20, 0),
        forecast=forecast,
        context=VisitScoreContext(
            priority=PlacePriority.MUST_VISIT,
            visit_minutes=90,
            day_end=time(20, 0),
        ),
    )
    assert result.recommended_start is not None
    assert result.recommended_end is not None
    assert result.recommended_end.time() <= time(17, 0)


@pytest.mark.asyncio
async def test_best_time_excludes_closed_day() -> None:
    _, best = _engines()
    # Fort closed Friday
    fort = _place("fort-st-george")
    friday = date(2026, 8, 14)
    forecast = await DemoWeatherProvider().get_forecast(
        latitude=13.08, longitude=80.27, start_date=friday, end_date=friday
    )
    result = best.recommend(
        fort,
        days=[friday],
        day_start=time(9, 0),
        day_end=time(20, 0),
        forecast=forecast,
        context=VisitScoreContext(
            priority=PlacePriority.MUST_VISIT,
            visit_minutes=60,
            day_end=time(20, 0),
        ),
    )
    assert result.recommended_start is None
    assert result.confidence == "NONE"


@pytest.mark.asyncio
async def test_avoided_hours_respected() -> None:
    _, best = _engines()
    marina = _place("marina-beach")
    forecast = await DemoWeatherProvider().get_forecast(
        latitude=13.08, longitude=80.27, start_date=date(2026, 8, 15), end_date=date(2026, 8, 15)
    )
    result = best.recommend(
        marina,
        days=[date(2026, 8, 15)],
        day_start=time(9, 0),
        day_end=time(20, 0),
        forecast=forecast,
        context=VisitScoreContext(
            priority=PlacePriority.MUST_VISIT,
            visit_minutes=60,
            day_end=time(20, 0),
            avoided_windows=(TimeWindow(start=time(12, 0), end=time(16, 0)),),
            avoided_hard=True,
        ),
    )
    assert result.recommended_start is not None
    assert not (time(12, 0) <= result.recommended_start.time() < time(16, 0))


@pytest.mark.asyncio
async def test_demo_weather_deterministic() -> None:
    provider = DemoWeatherProvider()
    a = await provider.get_forecast(
        latitude=13.0827, longitude=80.2707, start_date=date(2026, 8, 15), end_date=date(2026, 8, 15)
    )
    b = await provider.get_forecast(
        latitude=13.0827, longitude=80.2707, start_date=date(2026, 8, 15), end_date=date(2026, 8, 15)
    )
    assert [(h.timestamp, h.temperature_c, h.precipitation_probability) for h in a.hourly] == [
        (h.timestamp, h.temperature_c, h.precipitation_probability) for h in b.hourly
    ]
    assert a.is_demo is True


@pytest.mark.asyncio
async def test_visit_score_zero_when_closed() -> None:
    visit, _ = _engines()
    place = _place("government-museum").model_copy(
        update={
            "opening_hours": OpeningHours(
                periods_by_day={
                    DayOfWeek.SATURDAY: [TimePeriod(opens=time(9, 0), closes=time(12, 0))]
                }
            )
        }
    )
    forecast = WeatherForecast(
        latitude=13.0,
        longitude=80.0,
        start=datetime(2026, 8, 15, 0, 0),
        end=datetime(2026, 8, 15, 23, 59),
        hourly=(
            WeatherSnapshot(
                latitude=13.0,
                longitude=80.0,
                timestamp=datetime(2026, 8, 15, 18, 0),
                temperature_c=28,
                feels_like_c=29,
                precipitation_probability=0.05,
                precipitation_mm=0,
                wind_speed_kmh=8,
                weather_condition=WeatherCondition.CLEAR,
                humidity=50,
                provider="demo",
                retrieved_at=datetime(2026, 8, 15, 8, 0),
                is_demo=True,
            ),
        ),
        daily=(),
        provider="demo",
        retrieved_at=datetime(2026, 8, 15, 8, 0),
        available=True,
        is_demo=True,
    )
    breakdown, _ = visit.score(
        place,
        datetime(2026, 8, 15, 18, 0),
        forecast=forecast,
        context=VisitScoreContext(
            priority=PlacePriority.MUST_VISIT,
            visit_minutes=60,
            day_end=time(20, 0),
        ),
    )
    assert breakdown.total == 0.0
