"""Structured opening-hours representation.

This is a pure data model plus a simple fact lookup (`is_open_at`). It
intentionally contains no scheduling or optimization logic -- the
best-time-to-visit engine (Phase 8) and multi-day scheduler (Phase 7) will
consume this data, but deciding *when* to schedule a visit is their
responsibility, not this model's.
"""

from __future__ import annotations

from datetime import datetime, time
from enum import IntEnum

from pydantic import BaseModel, model_validator


class DayOfWeek(IntEnum):
    MONDAY = 0
    TUESDAY = 1
    WEDNESDAY = 2
    THURSDAY = 3
    FRIDAY = 4
    SATURDAY = 5
    SUNDAY = 6


class TimePeriod(BaseModel):
    """A single open/close window within one day (supports split hours)."""

    opens: time
    closes: time

    model_config = {"frozen": True}

    @model_validator(mode="after")
    def _validate_order(self) -> TimePeriod:
        if self.closes <= self.opens:
            raise ValueError("closes must be after opens (overnight periods are not supported)")
        return self


class OpeningHours(BaseModel):
    """Weekly opening hours. An empty period list for a day means closed."""

    periods_by_day: dict[DayOfWeek, list[TimePeriod]] = {}
    is_24_hours: bool = False

    def is_open_at(self, moment: datetime) -> bool:
        """Whether the place is open at the given local date/time.

        Pure fact lookup against the stored schedule -- no ranking, no
        preference weighting, no scheduling decision.
        """
        if self.is_24_hours:
            return True

        day = DayOfWeek(moment.weekday())
        periods = self.periods_by_day.get(day, [])
        current_time = moment.time()
        return any(period.opens <= current_time < period.closes for period in periods)

    def is_open_on(self, day: DayOfWeek) -> bool:
        return self.is_24_hours or bool(self.periods_by_day.get(day))

    def windows_for(self, day: DayOfWeek) -> list[TimePeriod]:
        """Return opening windows for a weekday (empty ⇒ closed that day)."""
        if self.is_24_hours:
            return [TimePeriod(opens=time(0, 0), closes=time(23, 59))]
        return list(self.periods_by_day.get(day, []))

    def as_period_list(self) -> list[dict[str, str]]:
        """Flatten to a JSON-API-friendly list of `{day, opens, closes}` rows.

        Used by API schemas instead of exposing the enum-keyed dict directly.
        """
        rows: list[dict[str, str]] = []
        for day, periods in sorted(self.periods_by_day.items(), key=lambda item: item[0]):
            for period in periods:
                rows.append(
                    {
                        "day": day.name,
                        "opens": period.opens.strftime("%H:%M"),
                        "closes": period.closes.strftime("%H:%M"),
                    }
                )
        return rows
