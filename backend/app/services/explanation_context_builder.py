"""Build a clean explanation context from planning API payloads / domain results."""

from __future__ import annotations

from typing import Any

from app.domain.explanation import ItineraryExplanationContext


def build_explanation_context(
    *,
    plan: dict[str, Any] | None = None,
    schedule: dict[str, Any] | None = None,
    weather_aware: dict[str, Any] | None = None,
    preferences: dict[str, Any] | None = None,
) -> ItineraryExplanationContext:
    """Normalize plan/schedule/weather-aware JSON into LLM-safe context."""
    wa = weather_aware or {}
    sched = schedule or wa.get("schedule") or {}
    plan_data = plan or sched.get("plan") or {}
    weather = wa.get("weather") or {}
    weather_days = wa.get("weather_days") or []
    best_times = wa.get("best_times") or []

    selected = list(plan_data.get("selected_places") or [])
    excluded = list(plan_data.get("excluded_places") or [])
    days = list(sched.get("days") or [])
    unscheduled = list(sched.get("unscheduled") or [])
    opt_meta = dict(plan_data.get("optimization_metadata") or {})
    sel_meta = dict(plan_data.get("selection_metadata") or {})
    sched_meta = dict(sched.get("scheduling_metadata") or {})
    route = plan_data.get("route") or {}

    selected_ids = frozenset(str(p.get("place_id")) for p in selected if p.get("place_id"))
    excluded_ids = frozenset(str(p.get("place_id")) for p in excluded if p.get("place_id"))
    must_ids = frozenset(
        str(p.get("place_id"))
        for p in selected
        if p.get("priority") == "MUST_VISIT" and p.get("place_id")
    )
    names: dict[str, str] = {}
    for p in selected + excluded:
        pid = p.get("place_id")
        if pid:
            names[str(pid)] = str(p.get("place_name") or pid)

    arrivals: dict[str, str] = {}
    for day in days:
        for stop in day.get("stops") or []:
            pid = stop.get("place_id")
            if pid and stop.get("arrival"):
                arrivals[str(pid)] = str(stop["arrival"])
                names.setdefault(str(pid), str(stop.get("place_name") or pid))

    route_order = tuple(str(x) for x in (route.get("route") or []) if x)
    algorithm = (
        str(opt_meta.get("algorithm"))
        if opt_meta.get("algorithm") is not None
        else (str(route.get("algorithm")) if route.get("algorithm") else None)
    )
    optimal_raw = opt_meta.get("optimal")
    if optimal_raw is None:
        optimal_raw = route.get("optimal")
    optimal = bool(optimal_raw) if optimal_raw is not None else None

    weather_available = bool(weather.get("available")) if weather else False
    if not weather and wa:
        weather_available = False

    feasible = bool(
        wa.get("feasible")
        if "feasible" in wa
        else sched.get("feasible")
        if "feasible" in sched
        else plan_data.get("feasible", True)
    )
    objective = plan_data.get("objective")

    # Compact LLM payload — only established facts
    place_stops: list[dict[str, Any]] = []
    for day in days:
        for stop in day.get("stops") or []:
            pid = str(stop.get("place_id") or "")
            weather_stop = _find_weather_stop(weather_days, pid)
            best = next((b for b in best_times if str(b.get("place_id")) == pid), None)
            place_stops.append(
                {
                    "place_id": pid,
                    "place_name": stop.get("place_name"),
                    "priority": stop.get("priority"),
                    "day": day.get("day"),
                    "date": day.get("date"),
                    "arrival": stop.get("arrival"),
                    "departure": stop.get("departure"),
                    "scheduling_reason": stop.get("scheduling_reason"),
                    "opening_hours_status": stop.get("opening_hours_status"),
                    "weather_reasons": list((weather_stop or {}).get("reasons") or []),
                    "visit_score": (weather_stop or {}).get("visit_score"),
                    "weather_suitability": (weather_stop or {}).get("weather_suitability"),
                    "rescheduled": bool((weather_stop or {}).get("rescheduled")),
                    "best_time": (
                        {
                            "recommended_start": best.get("recommended_start"),
                            "recommended_end": best.get("recommended_end"),
                            "score": best.get("score"),
                            "reasons": list(best.get("reasons") or []),
                            "alternatives": list(best.get("alternatives") or [])[:2],
                            "avoid": list(best.get("avoid") or [])[:2],
                            "confidence": best.get("confidence"),
                        }
                        if best
                        else None
                    ),
                }
            )

    payload: dict[str, Any] = {
        "feasible": feasible,
        "objective": objective,
        "preferences": preferences or plan_data.get("preference_metadata") or {},
        "selection": {
            "selected": [
                {
                    "place_id": p.get("place_id"),
                    "place_name": p.get("place_name"),
                    "priority": p.get("priority"),
                    "score": p.get("score"),
                    "visit_duration_minutes": p.get("visit_duration_minutes"),
                }
                for p in selected
            ],
            "excluded": [
                {
                    "place_id": p.get("place_id"),
                    "place_name": p.get("place_name"),
                    "priority": p.get("priority"),
                    "reason_code": p.get("reason_code"),
                    "reason": p.get("reason"),
                    "score": p.get("score"),
                }
                for p in excluded
            ],
            "metadata": sel_meta,
            "constraints": plan_data.get("constraints") or {},
            "relaxation_suggestions": list(
                plan_data.get("relaxation_suggestions") or []
            ),
        },
        "route": {
            "algorithm": algorithm,
            "optimal": optimal,
            "route_names": list(route.get("route_names") or []),
            "route": list(route_order),
            "total_travel_time_minutes": route.get("total_travel_time_minutes"),
            "total_distance_km": route.get("total_distance_km"),
            "selection_reason": opt_meta.get("selection_reason")
            or route.get("selection_reason"),
            "metadata": opt_meta,
        },
        "schedule": {
            "summary": sched.get("summary") or {},
            "days": [
                {
                    "day": d.get("day"),
                    "date": d.get("date"),
                    "travel_time_minutes": d.get("travel_time_minutes"),
                    "distance_km": d.get("distance_km"),
                    "stop_count": len(d.get("stops") or []),
                    "stop_names": [
                        s.get("place_name") for s in (d.get("stops") or [])
                    ],
                }
                for d in days
            ],
            "unscheduled": [
                {
                    "place_id": u.get("place_id"),
                    "place_name": u.get("place_name"),
                    "priority": u.get("priority"),
                    "reason_code": u.get("reason_code"),
                    "reason": u.get("reason"),
                }
                for u in unscheduled
            ],
            "score": sched.get("score"),
            "metadata": sched_meta,
            "stops": place_stops,
        },
        "weather": {
            "available": weather_available,
            "provider": weather.get("provider"),
            "reason": weather.get("reason"),
            "is_demo": weather.get("is_demo"),
            "reschedule_count": wa.get("reschedule_count", 0),
            "days": [
                {
                    "date": wd.get("date"),
                    "outdoor_suitability": wd.get("outdoor_suitability"),
                    "day_score": wd.get("day_score"),
                    "min_temperature_c": wd.get("min_temperature_c"),
                    "max_temperature_c": wd.get("max_temperature_c"),
                    "precipitation_probability": wd.get("precipitation_probability"),
                }
                for wd in weather_days
            ],
        },
    }

    return ItineraryExplanationContext(
        payload=payload,
        selected_place_ids=selected_ids,
        excluded_place_ids=excluded_ids,
        must_visit_ids=must_ids,
        place_names_by_id=names,
        scheduled_arrivals=arrivals,
        route_order=route_order,
        algorithm=algorithm,
        optimal=optimal,
        weather_available=weather_available,
        feasible=feasible,
        objective=str(objective) if objective is not None else None,
    )


def _find_weather_stop(
    weather_days: list[dict[str, Any]], place_id: str
) -> dict[str, Any] | None:
    for day in weather_days:
        for stop in day.get("stops") or []:
            if str(stop.get("place_id")) == place_id:
                return stop
    return None
