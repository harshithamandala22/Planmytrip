"""Multi-day time-aware itinerary domain models (Phase 7).

Phase 5 orders places. Phase 6 selects places. Phase 7 assigns day + clock time.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from datetime import date, datetime, time
from enum import StrEnum

from app.domain.enums import PlacePriority
from app.domain.planning import FeasibilityResult


class ItineraryItemKind(StrEnum):
    STOP = "STOP"
    TRAVEL = "TRAVEL"
    WAIT = "WAIT"
    MEAL = "MEAL"
    BREAK = "BREAK"


class MealType(StrEnum):
    BREAKFAST = "BREAKFAST"
    LUNCH = "LUNCH"
    DINNER = "DINNER"


@dataclass(frozen=True, slots=True)
class TimeWindow:
    """Generic [start, end) style clock window (same calendar day)."""

    start: time
    end: time

    def contains(self, moment: time) -> bool:
        return self.start <= moment < self.end

    def overlaps(self, other_start: time, other_end: time) -> bool:
        return other_start < self.end and other_end > self.start

    def as_label(self) -> str:
        return f"{self.start.strftime('%H:%M')}-{self.end.strftime('%H:%M')}"


@dataclass(frozen=True, slots=True)
class TravelSegment:
    from_place_id: str
    from_place_name: str
    to_place_id: str
    to_place_name: str
    departure: datetime
    arrival: datetime
    travel_minutes: float
    distance_km: float


@dataclass(frozen=True, slots=True)
class WaitSegment:
    place_id: str
    place_name: str
    start: datetime
    end: datetime
    wait_minutes: float
    reason: str


@dataclass(frozen=True, slots=True)
class MealSlot:
    meal_type: MealType
    start: datetime
    end: datetime
    duration_minutes: int


@dataclass(frozen=True, slots=True)
class BreakSlot:
    start: datetime
    end: datetime
    duration_minutes: int
    reason: str


@dataclass(frozen=True, slots=True)
class ItineraryStop:
    place_id: str
    place_name: str
    priority: PlacePriority
    arrival: datetime
    departure: datetime
    visit_duration_minutes: int
    travel_from_previous_minutes: float
    distance_from_previous_km: float
    estimated_cost: float
    opening_hours_status: str
    scheduling_reason: str
    waited_minutes: float = 0.0


@dataclass(frozen=True, slots=True)
class ItineraryTimelineItem:
    kind: ItineraryItemKind
    start: datetime
    end: datetime
    label: str
    place_id: str | None = None
    place_name: str | None = None
    priority: PlacePriority | None = None
    travel_minutes: float | None = None
    distance_km: float | None = None
    visit_duration_minutes: int | None = None
    meal_type: MealType | None = None
    details: str | None = None


@dataclass(frozen=True, slots=True)
class ItineraryDay:
    day_number: int
    date: date
    start_time: time
    end_time: time
    start_location_id: str
    start_location_name: str
    end_location_id: str | None
    end_location_name: str | None
    stops: tuple[ItineraryStop, ...]
    travel_segments: tuple[TravelSegment, ...]
    waits: tuple[WaitSegment, ...]
    meals: tuple[MealSlot, ...]
    breaks: tuple[BreakSlot, ...]
    timeline: tuple[ItineraryTimelineItem, ...]
    total_visit_duration_minutes: int
    total_travel_duration_minutes: float
    total_distance_km: float
    total_cost: float
    utilization: float
    feasible: bool
    violations: tuple[str, ...] = ()


@dataclass(frozen=True, slots=True)
class ItinerarySummary:
    start_date: date
    end_date: date
    number_of_days: int
    total_distance_km: float
    total_travel_time_minutes: float
    total_visit_time_minutes: int
    total_cost: float
    scheduled_attractions: int
    unscheduled_attractions: int


@dataclass(frozen=True, slots=True)
class UnscheduledPlace:
    place_id: str
    place_name: str
    priority: PlacePriority
    reason_code: str
    reason: str


@dataclass(frozen=True, slots=True)
class ScheduleScoreBreakdown:
    opening_hours: float
    preferred_hours: float
    avoided_hours: float
    utilization: float
    travel_efficiency: float
    meal_compatibility: float
    continuity: float
    total: float


@dataclass(frozen=True, slots=True)
class ScheduledItinerary:
    feasible: bool
    days: tuple[ItineraryDay, ...]
    summary: ItinerarySummary
    unscheduled: tuple[UnscheduledPlace, ...]
    feasibility: FeasibilityResult
    score: ScheduleScoreBreakdown | None
    relaxation_suggestions: tuple[str, ...] = ()
    metadata: dict[str, str | int | float | bool] = field(default_factory=dict)
    message: str | None = None
