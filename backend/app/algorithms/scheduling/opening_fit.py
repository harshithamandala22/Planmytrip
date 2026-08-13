"""Opening-hours visit fitting (deterministic, no I/O)."""

from __future__ import annotations

from dataclasses import dataclass
from datetime import date, datetime, time

from app.algorithms.scheduling.time_utils import add_minutes, combine, overlaps_window
from app.domain.itinerary import TimeWindow
from app.domain.opening_hours import DayOfWeek, OpeningHours, TimePeriod
from app.domain.place import Place


@dataclass(frozen=True, slots=True)
class FeasibleVisitSlot:
    arrival: datetime
    departure: datetime
    wait_minutes: float
    window: TimePeriod | None
    status: str
    reason: str


def _day_windows(hours: OpeningHours | None, day: date) -> list[TimePeriod]:
    if hours is None:
        # Unknown hours → treat as open all day (soft assumption; documented).
        return [TimePeriod(opens=time(0, 0), closes=time(23, 59))]
    return hours.windows_for(DayOfWeek(day.weekday()))


def place_open_on(place: Place, day: date) -> bool:
    hours = place.opening_hours
    if hours is None:
        return True
    return hours.is_open_on(DayOfWeek(day.weekday()))


def visit_fits_window(
    arrival: datetime,
    departure: datetime,
    window: TimePeriod,
) -> bool:
    return window.opens <= arrival.time() and departure.time() <= window.closes


def find_feasible_visit_slot(
    *,
    place: Place,
    earliest_arrival: datetime,
    visit_minutes: int,
    day_end: time,
    allow_wait: bool,
    max_wait_minutes: float,
    avoided_windows: tuple[TimeWindow, ...] = (),
    avoided_hard: bool = True,
) -> FeasibleVisitSlot | None:
    """Find earliest feasible [arrival, departure] on the arrival's date.

    A visit is valid only if arrival ≥ opens and departure ≤ closes for some
    window on that day. Optional waiting until opening is recorded explicitly.
    """
    day = earliest_arrival.date()
    day_close = combine(day, day_end)
    windows = _day_windows(place.opening_hours, day)
    if not windows:
        return None

    for window in sorted(windows, key=lambda w: w.opens):
        window_open = combine(day, window.opens)
        window_close = combine(day, window.closes)

        if earliest_arrival >= window_close:
            continue

        wait = 0.0
        arrival = earliest_arrival
        if arrival < window_open:
            if not allow_wait:
                continue
            wait = (window_open - arrival).total_seconds() / 60.0
            if wait > max_wait_minutes + 1e-9:
                continue
            arrival = window_open

        departure = add_minutes(arrival, visit_minutes)
        if departure > window_close or departure > day_close:
            continue
        if not visit_fits_window(arrival, departure, window):
            continue

        opening_wait = wait
        if avoided_hard and avoided_windows:
            blocked = any(
                overlaps_window(arrival, departure, aw.start, aw.end)
                for aw in avoided_windows
            )
            if blocked:
                # Try shifting past avoided hours (does not consume opening-wait budget).
                shifted = _shift_past_avoided(
                    arrival=arrival,
                    visit_minutes=visit_minutes,
                    window_close=window_close,
                    day_close=day_close,
                    avoided_windows=avoided_windows,
                )
                if shifted is None:
                    continue
                arrival, departure = shifted

        status = "OPEN"
        reason = "Scheduled within opening hours."
        if opening_wait > 1e-9:
            status = "WAITED_FOR_OPENING"
            reason = (
                f"Arrived before opening; waited {opening_wait:.0f} min until "
                f"{add_minutes(earliest_arrival, opening_wait).strftime('%H:%M')}."
            )
            wait = opening_wait
        elif arrival > earliest_arrival:
            status = "SHIFTED_AVOIDED_HOURS"
            wait = (arrival - earliest_arrival).total_seconds() / 60.0
            reason = (
                f"Shifted to {arrival.strftime('%H:%M')} to avoid restricted hours."
            )
        else:
            wait = 0.0

        return FeasibleVisitSlot(
            arrival=arrival,
            departure=departure,
            wait_minutes=wait,
            window=window,
            status=status,
            reason=reason,
        )

    return None


def _shift_past_avoided(
    *,
    arrival: datetime,
    visit_minutes: int,
    window_close: datetime,
    day_close: datetime,
    avoided_windows: tuple[TimeWindow, ...],
) -> tuple[datetime, datetime] | None:
    candidate = arrival
    for _ in range(8):
        departure = add_minutes(candidate, visit_minutes)
        if departure > window_close or departure > day_close:
            return None
        hit = next(
            (
                aw
                for aw in avoided_windows
                if overlaps_window(candidate, departure, aw.start, aw.end)
            ),
            None,
        )
        if hit is None:
            return candidate, departure
        candidate = combine(candidate.date(), hit.end)
    return None
