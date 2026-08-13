"""Scheduling request configuration (Phase 7)."""

from __future__ import annotations

from dataclasses import dataclass, field
from datetime import date, time

from app.domain.itinerary import TimeWindow
from app.domain.planning import TripConstraints, TripObjective


def parse_clock(value: str) -> time:
    parts = value.strip().split(":")
    if len(parts) != 2:
        raise ValueError(f"Invalid clock time: {value!r}")
    hour, minute = int(parts[0]), int(parts[1])
    return time(hour=hour, minute=minute)


def parse_time_window(value: str) -> TimeWindow:
    """Parse ``HH:MM-HH:MM`` into a TimeWindow."""
    cleaned = value.strip().replace("–", "-").replace("—", "-")
    if "-" not in cleaned:
        raise ValueError(f"Invalid time window: {value!r}")
    left, right = cleaned.split("-", 1)
    start = parse_clock(left)
    end = parse_clock(right)
    if end <= start:
        raise ValueError(f"Time window end must be after start: {value!r}")
    return TimeWindow(start=start, end=end)


@dataclass(frozen=True, slots=True)
class MealDurations:
    breakfast: int = 30
    lunch: int = 60
    dinner: int = 60


@dataclass(frozen=True, slots=True)
class MealTargets:
    breakfast: time = time(8, 30)
    lunch: time = time(13, 0)
    dinner: time = time(19, 0)


@dataclass(frozen=True, slots=True)
class ScheduleWeights:
    opening_hours: float = 0.25
    preferred_hours: float = 0.15
    avoided_hours: float = 0.20
    utilization: float = 0.15
    travel_efficiency: float = 0.15
    meal_compatibility: float = 0.05
    continuity: float = 0.05


@dataclass(frozen=True, slots=True)
class ScheduleRequestConfig:
    """Clock/day parameters for the Phase 7 scheduler."""

    start_date: date
    end_date: date
    day_start: time = time(9, 0)
    day_end: time = time(20, 0)
    accommodation_id: str | None = None
    return_to_accommodation: bool = False
    meal_durations: MealDurations = field(default_factory=MealDurations)
    meal_targets: MealTargets = field(default_factory=MealTargets)
    break_duration_minutes: int = 20
    break_every_minutes: int = 180
    allow_wait_for_opening: bool = True
    max_wait_minutes: float = 90.0
    preferred_windows: tuple[TimeWindow, ...] = ()
    avoided_windows: tuple[TimeWindow, ...] = ()
    avoided_windows_hard: bool = True
    max_daily_travel_time_minutes: float | None = None
    max_daily_distance_km: float | None = None
    max_attractions_per_day: int | None = None
    min_attractions_per_day: int | None = None
    objective: TripObjective = TripObjective.BALANCED
    constraints: TripConstraints = field(default_factory=TripConstraints)
    schedule_weights: ScheduleWeights = field(default_factory=ScheduleWeights)
    # Phase 9 → Phase 8: qualitative weather sensitivity multipliers (1.0 = default)
    rain_sensitivity_multiplier: float = 1.0
    heat_sensitivity_multiplier: float = 1.0

    @property
    def number_of_days(self) -> int:
        return (self.end_date - self.start_date).days + 1

    @property
    def available_minutes_per_day(self) -> int:
        start_m = self.day_start.hour * 60 + self.day_start.minute
        end_m = self.day_end.hour * 60 + self.day_end.minute
        return max(0, end_m - start_m)
