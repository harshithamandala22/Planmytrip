"""Deterministic template explanations when the LLM is unavailable or invalid."""

from __future__ import annotations

from app.domain.explanation import (
    DayExplanation,
    ExclusionExplanation,
    ExplanationMetadata,
    ItineraryExplanation,
    ItineraryExplanationContext,
    PlaceExplanation,
)
from app.llm.explanation_prompts import ITINERARY_EXPLANATION_PROMPT_VERSION


def build_deterministic_explanation(
    context: ItineraryExplanationContext,
    *,
    provider: str = "deterministic",
    model: str = "template-v1",
    retry_count: int = 0,
    llm_available: bool = False,
    failure_type: str | None = "llm_unavailable",
    is_demo: bool = False,
) -> ItineraryExplanation:
    payload = context.payload
    selection = payload.get("selection") or {}
    selected = list(selection.get("selected") or [])
    excluded = list(selection.get("excluded") or [])
    route = payload.get("route") or {}
    schedule = payload.get("schedule") or {}
    weather = payload.get("weather") or {}
    days_meta = list(schedule.get("days") or [])
    stops = list(schedule.get("stops") or [])

    must_n = sum(1 for p in selected if p.get("priority") == "MUST_VISIT")
    nice_n = sum(1 for p in selected if p.get("priority") == "NICE_TO_HAVE")
    disc_n = sum(1 for p in selected if p.get("priority") == "DISCOVERED")
    objective = context.objective or "BALANCED"
    summary = schedule.get("summary") or {}
    n_days = summary.get("number_of_days") or len(days_meta) or 1

    overview_parts = [
        f"Your {n_days}-day trip is planned under a {objective.replace('_', ' ').title()} "
        f"objective with {len(selected)} selected attraction(s)",
    ]
    if must_n:
        overview_parts.append(f"including {must_n} must-visit stop(s)")
    if nice_n or disc_n:
        overview_parts.append(
            f"plus {nice_n + disc_n} optional/discovered place(s) that fit the constraints"
        )
    overview = ". ".join(overview_parts) + "."
    if excluded:
        overview += (
            f" {len(excluded)} optional place(s) were not included based on "
            "constraint and ranking results."
        )
    if not context.weather_available:
        overview += (
            " Weather data was unavailable, so the itinerary uses time and "
            "opening-hour constraints without weather-based optimization."
        )
    elif weather.get("reschedule_count"):
        overview += (
            f" Weather intelligence adjusted {weather.get('reschedule_count')} "
            "stop time(s) toward more favorable forecast windows."
        )

    day_explanations: list[DayExplanation] = []
    for d in days_meta:
        names = [str(n) for n in (d.get("stop_names") or []) if n]
        if names:
            summary_text = (
                f"Day {d.get('day')} ({d.get('date')}) visits "
                + ", ".join(names)
                + f" with about {float(d.get('travel_time_minutes') or 0):.0f} minutes "
                "of travel."
            )
        else:
            summary_text = (
                f"Day {d.get('day')} ({d.get('date')}) has no attractions scheduled."
            )
        highlights: list[str] = []
        if d.get("distance_km") is not None:
            highlights.append(f"Distance ~{float(d['distance_km']):.1f} km")
        day_explanations.append(
            DayExplanation(
                day=int(d.get("day") or len(day_explanations) + 1),
                date=d.get("date"),
                summary=summary_text,
                highlights=tuple(highlights),
            )
        )

    place_reasons: list[PlaceExplanation] = []
    selection_explanations: list[PlaceExplanation] = []
    for stop in stops:
        pid = str(stop.get("place_id") or "")
        name = str(stop.get("place_name") or pid)
        bullets: list[str] = []
        if stop.get("scheduling_reason"):
            bullets.append(str(stop["scheduling_reason"]))
        if stop.get("opening_hours_status"):
            bullets.append(f"Opening status: {stop['opening_hours_status']}")
        for reason in list(stop.get("weather_reasons") or [])[:3]:
            bullets.append(str(reason))
        if stop.get("rescheduled"):
            bullets.append("Arrival was adjusted using weather VisitScore improvement.")
        best = stop.get("best_time") or {}
        if best.get("recommended_start") and best.get("recommended_end"):
            bullets.append(
                "Recommended window from best-time engine: "
                f"{best['recommended_start']}–{best['recommended_end']}"
            )
        arrival = stop.get("arrival")
        reason = (
            f"{name} is scheduled"
            + (f" at {arrival}" if arrival else "")
            + " based on opening hours, travel continuity, and available scores."
        )
        place_reasons.append(
            PlaceExplanation(
                place_id=pid,
                place_name=name,
                reason=reason,
                bullets=tuple(bullets[:6]),
            )
        )

    for p in selected:
        pid = str(p.get("place_id") or "")
        name = str(p.get("place_name") or pid)
        priority = str(p.get("priority") or "SELECTED")
        selection_explanations.append(
            PlaceExplanation(
                place_id=pid,
                place_name=name,
                reason=(
                    f"{name} was included as {priority.replace('_', ' ')} "
                    f"with selection score {p.get('score')}."
                ),
                bullets=(),
            )
        )

    exclusions = [
        ExclusionExplanation(
            place_id=str(e.get("place_id") or ""),
            place_name=str(e.get("place_name") or e.get("place_id") or ""),
            reason=str(e.get("reason") or "Not selected under current constraints."),
            reason_code=e.get("reason_code"),
        )
        for e in excluded
    ]

    tradeoffs: list[str] = []
    for suggestion in list(selection.get("relaxation_suggestions") or [])[:4]:
        tradeoffs.append(str(suggestion))
    if excluded:
        first = excluded[0]
        tradeoffs.append(
            f"{first.get('place_name')} was omitted: {first.get('reason')}"
        )

    weather_notes: list[str] = []
    if not context.weather_available:
        weather_notes.append(
            "Weather data was unavailable, so the itinerary was generated using "
            "time and opening-hour constraints without weather-based optimization."
        )
    else:
        weather_notes.append(
            "Forecast data was available; VisitScore and best-time recommendations "
            "used deterministic weather suitability scores."
        )
        if weather.get("reschedule_count"):
            weather_notes.append(
                f"{weather.get('reschedule_count')} stop(s) were shifted when the "
                "improvement met the configured weather reschedule threshold."
            )

    scheduling_notes = [
        "The itinerary was distributed across days using the scheduler's "
        f"{(schedule.get('metadata') or {}).get('scheduler_algorithm', 'earliest-feasible')} "
        "strategy while respecting opening hours, travel time, and day boundaries."
    ]

    algo = context.algorithm or "UNKNOWN"
    if context.optimal:
        algo_note = (
            f"Route ordering used {algo}. The optimizer reports an exact/optimal "
            "result for this stop count."
        )
    elif "NEAREST" in algo.upper() or "2_OPT" in algo.upper() or "2-OPT" in algo.upper():
        algo_note = (
            f"Route ordering used {algo}. Exact optimality is not guaranteed because "
            "the candidate count exceeded the exact DP threshold."
        )
    else:
        reason = route.get("selection_reason") or "configured algorithm selection rules"
        algo_note = f"Route ordering used {algo} ({reason})."

    meta = ExplanationMetadata(
        provider=provider,
        model=model,
        prompt_version=ITINERARY_EXPLANATION_PROMPT_VERSION,
        latency_ms=0,
        success=True,
        validation_success=True,
        grounding_success=True,
        retry_count=retry_count,
        llm_available=llm_available,
        used_fallback=True,
        failure_type=failure_type,
        is_demo=is_demo,
        explanation_types=(
            "TRIP_OVERVIEW",
            "DAY_SUMMARY",
            "PLACE_REASON",
            "SELECTION_REASON",
            "EXCLUSION_REASON",
            "WEATHER_REASON",
            "ALGORITHM",
        ),
    )

    return ItineraryExplanation(
        overview=overview,
        days=tuple(day_explanations),
        place_reasons=tuple(place_reasons),
        selection_explanations=tuple(selection_explanations),
        exclusions=tuple(exclusions),
        tradeoffs=tuple(tradeoffs[:8]),
        weather_notes=tuple(weather_notes),
        scheduling_notes=tuple(scheduling_notes),
        algorithm_notes=(algo_note,),
        metadata=meta,
    )
