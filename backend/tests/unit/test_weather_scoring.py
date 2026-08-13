from __future__ import annotations

from datetime import datetime

from app.algorithms.weather.suitability import ComfortThresholds, WeatherSuitabilityEngine
from app.domain.enums import IndoorOutdoor
from app.domain.weather import WeatherCondition, WeatherSnapshot
from app.providers.places.demo_data import DEMO_PLACES


def _engine() -> WeatherSuitabilityEngine:
    return WeatherSuitabilityEngine(
        ComfortThresholds(
            comfortable_min_c=18,
            comfortable_max_c=32,
            extreme_heat_c=38,
            extreme_cold_c=5,
        )
    )


def _snap(**kwargs) -> WeatherSnapshot:
    base = dict(
        latitude=13.0,
        longitude=80.0,
        timestamp=datetime(2026, 8, 15, 13, 0),
        temperature_c=30.0,
        feels_like_c=32.0,
        precipitation_probability=0.1,
        precipitation_mm=0.0,
        wind_speed_kmh=10.0,
        weather_condition=WeatherCondition.CLEAR,
        humidity=60.0,
        provider="demo",
        retrieved_at=datetime(2026, 8, 15, 8, 0),
        is_demo=True,
    )
    base.update(kwargs)
    return WeatherSnapshot(**base)


def _place(name_key: str, indoor: IndoorOutdoor | None = None):
    for p in DEMO_PLACES:
        if name_key in p.provider_place_id:
            if indoor is not None:
                return p.model_copy(update={"indoor_outdoor": indoor})
            return p
    raise AssertionError(name_key)


def test_outdoor_hot_weather_decreases_score() -> None:
    eng = _engine()
    place = _place("marina-beach", IndoorOutdoor.OUTDOOR)
    cool = eng.score(place, _snap(temperature_c=28, feels_like_c=29))
    hot = eng.score(place, _snap(temperature_c=39, feels_like_c=42))
    assert hot.total < cool.total


def test_outdoor_rain_decreases_significantly() -> None:
    eng = _engine()
    place = _place("marina-beach", IndoorOutdoor.OUTDOOR)
    dry = eng.score(place, _snap(precipitation_probability=0.05, precipitation_mm=0))
    wet = eng.score(
        place,
        _snap(
            precipitation_probability=0.8,
            precipitation_mm=5,
            weather_condition=WeatherCondition.HEAVY_RAIN,
        ),
    )
    assert wet.total < dry.total - 0.15


def test_indoor_rain_relatively_stable() -> None:
    eng = _engine()
    place = _place("government-museum", IndoorOutdoor.INDOOR)
    dry = eng.score(place, _snap(precipitation_probability=0.05))
    wet = eng.score(
        place,
        _snap(
            precipitation_probability=0.8,
            precipitation_mm=5,
            weather_condition=WeatherCondition.RAIN,
        ),
    )
    assert abs(wet.total - dry.total) < 0.15


def test_comfortable_weather_high_score() -> None:
    eng = _engine()
    place = _place("marina-beach", IndoorOutdoor.OUTDOOR)
    score = eng.score(place, _snap(temperature_c=27, feels_like_c=28, precipitation_probability=0.05))
    assert score.total >= 0.75


def test_windy_beach_decreases() -> None:
    eng = _engine()
    place = _place("marina-beach", IndoorOutdoor.OUTDOOR)
    calm = eng.score(place, _snap(wind_speed_kmh=8))
    windy = eng.score(place, _snap(wind_speed_kmh=35))
    assert windy.total < calm.total


def test_unknown_indoor_outdoor_neutral() -> None:
    eng = _engine()
    wet = _snap(precipitation_probability=0.8, weather_condition=WeatherCondition.RAIN)
    unknown = eng.score(_place("marina-beach", IndoorOutdoor.UNKNOWN), wet)
    outdoor = eng.score(_place("marina-beach", IndoorOutdoor.OUTDOOR), wet)
    # UNKNOWN must not be treated as fully outdoor — rain component milder.
    assert unknown.rain > outdoor.rain
    assert unknown.indoor_outdoor_factor < outdoor.indoor_outdoor_factor


def test_missing_weather_neutral() -> None:
    eng = _engine()
    place = _place("marina-beach")
    score = eng.score(place, None)
    assert score.weather_data_available is False
    assert score.total == 0.5
