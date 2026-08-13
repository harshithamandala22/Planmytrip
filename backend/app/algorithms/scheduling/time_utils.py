"""Clock/datetime helpers for the scheduler (no provider I/O)."""

from __future__ import annotations

from datetime import date, datetime, time, timedelta


def combine(day: date, clock: time) -> datetime:
    return datetime.combine(day, clock)


def add_minutes(moment: datetime, minutes: float) -> datetime:
    return moment + timedelta(minutes=float(minutes))


def minutes_between(start: datetime, end: datetime) -> float:
    return (end - start).total_seconds() / 60.0


def clock_minutes(clock: time) -> int:
    return clock.hour * 60 + clock.minute


def overlaps_window(
    start: datetime,
    end: datetime,
    window_start: time,
    window_end: time,
) -> bool:
    """Whether [start, end) overlaps the same-day clock window."""
    day = start.date()
    win_start = combine(day, window_start)
    win_end = combine(day, window_end)
    return start < win_end and end > win_start
