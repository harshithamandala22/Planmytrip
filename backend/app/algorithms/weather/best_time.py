"""Best-time-to-visit engine — opening-hours aware, deterministic."""

from __future__ import annotations

from datetime import date, datetime, time, timedelta

from app.algorithms.scheduling.opening_fit import find_feasible_visit_slot, place_open_on
from app.algorithms.weather.visit_score import VisitScoreContext, VisitScoreEngine
from app.domain.place import Place
from app.domain.weather import (
    BestVisitAlternative,
    BestVisitTime,
    WeatherForecast,
)


class BestTimeEngine:
    def __init__(
        self,
        visit_score: VisitScoreEngine,
        *,
        step_minutes: int = 60,
    ) -> None:
        self._visit_score = visit_score
        self._step = max(15, step_minutes)

    def recommend(
        self,
        place: Place,
        *,
        days: list[date],
        day_start: time,
        day_end: time,
        forecast: WeatherForecast | None,
        context: VisitScoreContext,
    ) -> BestVisitTime:
        candidates: list[BestVisitAlternative] = []
        for day in days:
            if not place_open_on(place, day):
                continue
            moment = datetime.combine(day, day_start)
            end_bound = datetime.combine(day, day_end)
            while moment < end_bound:
                slot = find_feasible_visit_slot(
                    place=place,
                    earliest_arrival=moment,
                    visit_minutes=context.visit_minutes,
                    day_end=day_end,
                    allow_wait=True,
                    max_wait_minutes=45,
                    avoided_windows=context.avoided_windows if context.avoided_hard else (),
                    avoided_hard=context.avoided_hard,
                )
                if slot is not None and slot.arrival.date() == day:
                    breakdown, weather = self._visit_score.score(
                        place,
                        slot.arrival,
                        forecast=forecast,
                        context=context,
                    )
                    if breakdown.total > 0:
                        candidates.append(
                            BestVisitAlternative(
                                start=slot.arrival,
                                end=slot.departure,
                                score=breakdown.total,
                                weather=weather,
                                reasons=breakdown.reasons,
                            )
                        )
                moment += timedelta(minutes=self._step)

        if not candidates:
            return BestVisitTime(
                place_id=str(place.id),
                place_name=place.name,
                recommended_start=None,
                recommended_end=None,
                score=None,
                weather=None,
                alternatives=(),
                avoid=(),
                reasons=("No feasible opening-hours window found for weather evaluation.",),
                weather_data_available=bool(forecast and forecast.available),
                confidence="NONE",
            )

        ranked = sorted(candidates, key=lambda c: (-c.score, c.start))
        # Deduplicate near-identical starts (within step).
        unique: list[BestVisitAlternative] = []
        for cand in ranked:
            if unique and abs((cand.start - unique[-1].start).total_seconds()) < self._step * 60:
                continue
            unique.append(cand)

        best = unique[0]
        alternatives = tuple(unique[1:4])
        avoid = tuple(sorted(unique, key=lambda c: (c.score, c.start))[:2])
        weather_ok = best.weather is not None
        confidence = "HIGH" if weather_ok else "LOW"
        if weather_ok and forecast and forecast.is_demo:
            confidence = "MEDIUM"

        return BestVisitTime(
            place_id=str(place.id),
            place_name=place.name,
            recommended_start=best.start,
            recommended_end=best.end,
            score=best.score,
            weather=best.weather,
            alternatives=alternatives,
            avoid=avoid,
            reasons=best.reasons
            or (
                f"Best feasible VisitScore {best.score:.2f} among opening-hours windows.",
            ),
            weather_data_available=weather_ok,
            confidence=confidence,
        )
