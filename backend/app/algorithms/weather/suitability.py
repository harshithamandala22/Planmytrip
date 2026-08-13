"""WeatherSuitability(place, weather) — deterministic & explainable."""

from __future__ import annotations

from dataclasses import dataclass

from app.domain.enums import IndoorOutdoor
from app.domain.place import Place
from app.domain.weather import WeatherCondition, WeatherScoreBreakdown, WeatherSnapshot


@dataclass(frozen=True, slots=True)
class ComfortThresholds:
    comfortable_min_c: float
    comfortable_max_c: float
    extreme_heat_c: float
    extreme_cold_c: float


class WeatherSuitabilityEngine:
    def __init__(self, thresholds: ComfortThresholds) -> None:
        self._t = thresholds

    def score(
        self,
        place: Place,
        weather: WeatherSnapshot | None,
    ) -> WeatherScoreBreakdown:
        if weather is None:
            return WeatherScoreBreakdown(
                temperature=0.5,
                feels_like=0.5,
                rain=0.5,
                wind=0.5,
                condition=0.5,
                indoor_outdoor_factor=0.5,
                total=0.5,
                weather_data_available=False,
                reasons=("Weather data unavailable; using neutral suitability.",),
            )

        indoor = place.indoor_outdoor
        exposure = _exposure(indoor)  # 0 indoor … 1 outdoor

        temp_score, temp_reasons = _temperature_score(
            weather.temperature_c, self._t, exposure
        )
        feels_score, feels_reasons = _feels_like_score(
            weather.feels_like_c, self._t, exposure
        )
        rain_score, rain_reasons = _rain_score(
            weather.precipitation_probability,
            weather.precipitation_mm,
            exposure,
        )
        wind_score, wind_reasons = _wind_score(
            weather.wind_speed_kmh, exposure, place
        )
        cond_score, cond_reasons = _condition_score(weather.weather_condition, exposure)

        # Weighted blend — feels-like / rain / wind matter more outdoors.
        feels_w = 0.15 + 0.15 * exposure
        temp_w = 0.18 - 0.04 * exposure
        rain_w = 0.22 + 0.12 * exposure
        wind_w = 0.12 + 0.08 * exposure
        cond_w = 0.14
        io_w = 0.08
        total = (
            temp_w * temp_score
            + feels_w * feels_score
            + rain_w * rain_score
            + wind_w * wind_score
            + cond_w * cond_score
            + io_w * (1.0 - 0.35 * exposure)  # slight outdoor baseline risk
        )
        reasons = tuple(
            r
            for r in [
                *temp_reasons,
                *feels_reasons,
                *rain_reasons,
                *wind_reasons,
                *cond_reasons,
                f"Place classified as {indoor.value}.",
            ]
            if r
        )
        return WeatherScoreBreakdown(
            temperature=round(temp_score, 3),
            feels_like=round(feels_score, 3),
            rain=round(rain_score, 3),
            wind=round(wind_score, 3),
            condition=round(cond_score, 3),
            indoor_outdoor_factor=round(exposure, 3),
            total=round(max(0.0, min(1.0, total)), 3),
            weather_data_available=True,
            reasons=reasons,
        )


def _exposure(indoor: IndoorOutdoor) -> float:
    if indoor is IndoorOutdoor.INDOOR:
        return 0.0
    if indoor is IndoorOutdoor.OUTDOOR:
        return 1.0
    if indoor is IndoorOutdoor.MIXED:
        return 0.5
    return 0.25  # UNKNOWN — conservative neutral, not outdoor


def _temperature_score(
    temp: float, t: ComfortThresholds, exposure: float
) -> tuple[float, list[str]]:
    if t.comfortable_min_c <= temp <= t.comfortable_max_c:
        return 1.0, ["Temperature is within the comfortable range."]
    if temp >= t.extreme_heat_c:
        penalty = 0.15 + 0.55 * exposure
        return max(0.0, 1.0 - penalty), ["Extreme heat reduces outdoor comfort."]
    if temp <= t.extreme_cold_c:
        penalty = 0.15 + 0.55 * exposure
        return max(0.0, 1.0 - penalty), ["Extreme cold reduces outdoor comfort."]
    if temp > t.comfortable_max_c:
        over = temp - t.comfortable_max_c
        penalty = min(0.7, over * 0.08) * (0.3 + 0.7 * exposure)
        return max(0.0, 1.0 - penalty), ["Above comfortable temperature."]
    under = t.comfortable_min_c - temp
    penalty = min(0.7, under * 0.08) * (0.3 + 0.7 * exposure)
    return max(0.0, 1.0 - penalty), ["Below comfortable temperature."]


def _feels_like_score(
    feels: float, t: ComfortThresholds, exposure: float
) -> tuple[float, list[str]]:
    if feels <= t.comfortable_max_c + 2:
        return 1.0, []
    over = feels - t.comfortable_max_c
    penalty = min(0.85, over * 0.1) * (0.25 + 0.75 * exposure)
    reasons = []
    if over >= 4 and exposure > 0.2:
        reasons.append("Feels-like temperature is significantly higher than comfort.")
    return max(0.0, 1.0 - penalty), reasons


def _rain_score(prob: float, mm: float, exposure: float) -> tuple[float, list[str]]:
    # Indoor almost unaffected.
    if exposure <= 0.05:
        return 0.95, ["Indoor place — rain has little impact."]
    base_penalty = prob * (0.55 + 0.35 * exposure)
    if mm >= 3:
        base_penalty += 0.2 * exposure
    elif mm >= 1:
        base_penalty += 0.1 * exposure
    score = max(0.0, 1.0 - base_penalty)
    reasons: list[str] = []
    if prob >= 0.5 and exposure >= 0.5:
        reasons.append(
            f"Precipitation probability {prob:.0%} strongly reduces outdoor suitability."
        )
    elif prob >= 0.2 and exposure >= 0.5:
        reasons.append(f"Precipitation probability {prob:.0%} slightly reduces suitability.")
    return score, reasons


def _wind_score(wind_kmh: float, exposure: float, place: Place) -> tuple[float, list[str]]:
    categories = {c.lower() for c in place.categories}
    beach_like = bool(categories & {"beach", "viewpoint", "outdoors", "park", "nature"})
    if exposure <= 0.05:
        return 1.0, []
    threshold = 18.0 if beach_like else 35.0
    if wind_kmh < threshold * 0.5:
        return 1.0, []
    over = wind_kmh - threshold * 0.5
    penalty = min(0.85, over / 25.0) * (0.5 + 0.5 * exposure) * (1.35 if beach_like else 1.0)
    reasons = []
    if beach_like and wind_kmh >= 20:
        reasons.append("Elevated wind reduces beach/outdoor comfort.")
    return max(0.0, 1.0 - penalty), reasons


def _condition_score(
    condition: WeatherCondition, exposure: float
) -> tuple[float, list[str]]:
    table = {
        WeatherCondition.CLEAR: 1.0,
        WeatherCondition.PARTLY_CLOUDY: 0.9,
        WeatherCondition.CLOUDY: 0.8,
        WeatherCondition.FOG: 0.6,
        WeatherCondition.RAIN: 0.35,
        WeatherCondition.HEAVY_RAIN: 0.15,
        WeatherCondition.STORM: 0.05,
        WeatherCondition.SNOW: 0.4,
        WeatherCondition.UNKNOWN: 0.5,
    }
    base = table.get(condition, 0.5)
    # Blend toward 1.0 for indoor.
    score = base * exposure + (1.0 - exposure) * max(base, 0.85)
    reasons: list[str] = []
    if condition in {WeatherCondition.RAIN, WeatherCondition.HEAVY_RAIN, WeatherCondition.STORM} and exposure >= 0.5:
        reasons.append(f"Condition {condition.value} is unfavorable for outdoor visits.")
    return score, reasons
