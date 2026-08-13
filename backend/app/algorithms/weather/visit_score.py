"""Time-dependent VisitScore(place, time, context)."""

from __future__ import annotations

from dataclasses import dataclass
from datetime import datetime, time

from app.algorithms.scheduling.opening_fit import find_feasible_visit_slot
from app.algorithms.weather.suitability import WeatherSuitabilityEngine
from app.domain.enums import PlacePriority
from app.domain.itinerary import TimeWindow
from app.domain.place import Place
from app.domain.weather import (
    VisitScoreBreakdown,
    WeatherForecast,
    WeatherSnapshot,
)


@dataclass(frozen=True, slots=True)
class VisitScoreWeights:
    preference: float
    weather: float
    time_window: float
    comfort: float
    opening_hours: float


@dataclass(frozen=True, slots=True)
class VisitScoreContext:
    priority: PlacePriority
    visit_minutes: int
    day_end: time
    preferred_windows: tuple[TimeWindow, ...] = ()
    avoided_windows: tuple[TimeWindow, ...] = ()
    avoided_hard: bool = True
    preference_score: float = 0.5  # from interests / priority soft pref
    # Phase 9 qualitative sensitivity → Phase 8 scoring multipliers
    rain_sensitivity_multiplier: float = 1.0
    heat_sensitivity_multiplier: float = 1.0


class VisitScoreEngine:
    def __init__(
        self,
        suitability: WeatherSuitabilityEngine,
        weights: VisitScoreWeights,
    ) -> None:
        self._suitability = suitability
        self._w = weights

    def score(
        self,
        place: Place,
        moment: datetime,
        *,
        forecast: WeatherForecast | None,
        context: VisitScoreContext,
    ) -> tuple[VisitScoreBreakdown, WeatherSnapshot | None]:
        weather = forecast.snapshot_at(moment) if forecast and forecast.available else None
        weather_break = self._suitability.score(place, weather)
        weather_total = _apply_sensitivity(
            weather_break.total,
            rain_score=weather_break.rain,
            heat_score=weather_break.temperature,
            rain_mult=context.rain_sensitivity_multiplier,
            heat_mult=context.heat_sensitivity_multiplier,
        )

        opening = _opening_score(place, moment, context)
        time_window = _time_window_score(moment, context)
        comfort = weather_break.feels_like * 0.6 + weather_break.temperature * 0.4
        preference = max(0.0, min(1.0, context.preference_score))

        # If opening hours make the slot invalid, hard-zero the total.
        if opening <= 0.0:
            breakdown = VisitScoreBreakdown(
                preference=round(preference, 3),
                weather=round(weather_total, 3),
                time_window=round(time_window, 3),
                comfort=round(comfort, 3),
                opening_hours=0.0,
                total=0.0,
                weather_data_available=weather_break.weather_data_available,
                reasons=("Slot is incompatible with opening hours.",),
            )
            return breakdown, weather

        total = (
            self._w.preference * preference
            + self._w.weather * weather_total
            + self._w.time_window * time_window
            + self._w.comfort * comfort
            + self._w.opening_hours * opening
        )
        reasons = list(weather_break.reasons)
        if time_window >= 0.9 and context.preferred_windows:
            reasons.append("Falls within a preferred time window.")
        if opening >= 0.99:
            reasons.append("Opening hours permit this visit.")
        breakdown = VisitScoreBreakdown(
            preference=round(preference, 3),
            weather=round(weather_total, 3),
            time_window=round(time_window, 3),
            comfort=round(comfort, 3),
            opening_hours=round(opening, 3),
            total=round(total, 3),
            weather_data_available=weather_break.weather_data_available,
            reasons=tuple(reasons[:6]),
        )
        return breakdown, weather


def _apply_sensitivity(
    total: float,
    *,
    rain_score: float,
    heat_score: float,
    rain_mult: float,
    heat_mult: float,
) -> float:
    """Amplify rain/heat discomfort when user sensitivity > 1.0 (never invents weather)."""
    penalty = 0.0
    if rain_score < 0.5 and rain_mult != 1.0:
        penalty += (0.5 - rain_score) * max(0.0, rain_mult - 1.0) * 0.35
    if heat_score < 0.5 and heat_mult != 1.0:
        penalty += (0.5 - heat_score) * max(0.0, heat_mult - 1.0) * 0.35
    # LOW sensitivity softens penalties slightly
    if rain_mult < 1.0 and rain_score < 0.5:
        penalty -= (0.5 - rain_score) * (1.0 - rain_mult) * 0.2
    if heat_mult < 1.0 and heat_score < 0.5:
        penalty -= (0.5 - heat_score) * (1.0 - heat_mult) * 0.2
    return max(0.0, min(1.0, total - penalty))


def _opening_score(place: Place, moment: datetime, context: VisitScoreContext) -> float:
    slot = find_feasible_visit_slot(
        place=place,
        earliest_arrival=moment,
        visit_minutes=context.visit_minutes,
        day_end=context.day_end,
        allow_wait=False,
        max_wait_minutes=0,
        avoided_windows=context.avoided_windows if context.avoided_hard else (),
        avoided_hard=context.avoided_hard,
    )
    if slot is None:
        return 0.0
    # Exact start preferred; small wait not allowed here (wait=False).
    if slot.arrival != moment:
        return 0.0
    return 1.0


def _time_window_score(moment: datetime, context: VisitScoreContext) -> float:
    clock = moment.time()
    if context.avoided_hard and context.avoided_windows:
        for aw in context.avoided_windows:
            if aw.contains(clock):
                return 0.0
    if not context.preferred_windows:
        return 0.55
    for pw in context.preferred_windows:
        if pw.contains(clock):
            return 1.0
    return 0.35
