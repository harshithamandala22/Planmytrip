"""Lightweight fact-grounding checks against deterministic itinerary context."""

from __future__ import annotations

import re

from app.domain.explanation import ItineraryExplanation, ItineraryExplanationContext

_EXCLUDED_RE = re.compile(
    r"\b(was not included|were not included|was excluded|were excluded|"
    r"not selected|left out|dropped)\b",
    re.IGNORECASE,
)
_SELECTED_AS_EXCLUDED_RE = re.compile(
    r"\b(must[\s-]?visit).{0,40}\b(excluded|not included|dropped)\b",
    re.IGNORECASE,
)


def validate_explanation_grounding(
    explanation: ItineraryExplanation,
    context: ItineraryExplanationContext,
) -> list[str]:
    """Return grounding error messages (empty = OK)."""
    errors: list[str] = []
    selected_names = {
        context.place_names_by_id.get(pid, "").lower()
        for pid in context.selected_place_ids
    }
    selected_names.discard("")
    excluded_names = {
        context.place_names_by_id.get(pid, "").lower()
        for pid in context.excluded_place_ids
    }
    excluded_names.discard("")

    # place_reasons must refer to selected (or at least known scheduled) places
    for pr in explanation.place_reasons:
        if pr.place_id not in context.selected_place_ids and pr.place_id not in (
            context.scheduled_arrivals
        ):
            errors.append(
                f"place_reasons references unknown/non-selected place_id {pr.place_id}"
            )
        blob = f"{pr.reason} {' '.join(pr.bullets)}".lower()
        if _EXCLUDED_RE.search(blob) and pr.place_id in context.selected_place_ids:
            errors.append(
                f"place_reasons claims selected place {pr.place_name} was excluded"
            )

    for ex in explanation.exclusions:
        if ex.place_id in context.selected_place_ids:
            errors.append(
                f"exclusions lists selected place {ex.place_name} as excluded"
            )
        if (
            ex.place_id in context.must_visit_ids
            and ex.place_id not in context.excluded_place_ids
        ):
            errors.append(
                f"exclusions incorrectly treats MUST_VISIT {ex.place_name} as excluded"
            )
        if (
            context.excluded_place_ids
            and ex.place_id not in context.excluded_place_ids
            and ex.place_id not in context.selected_place_ids
            and ex.place_id not in context.place_names_by_id
        ):
            errors.append(f"exclusions references unknown place_id {ex.place_id}")

    for sel in explanation.selection_explanations:
        if sel.place_id not in context.selected_place_ids:
            errors.append(
                f"selection_explanations references non-selected place {sel.place_id}"
            )

    # Overview / notes contradiction scans for selected place names + "excluded"
    text_blobs = [
        explanation.overview,
        *explanation.tradeoffs,
        *explanation.weather_notes,
        *explanation.scheduling_notes,
        *explanation.algorithm_notes,
        *(d.summary for d in explanation.days),
    ]
    joined = "\n".join(text_blobs)
    if _SELECTED_AS_EXCLUDED_RE.search(joined):
        errors.append("text claims a MUST VISIT place was excluded")

    for name in selected_names:
        if not name:
            continue
        # "X was excluded" / "X was not included"
        pattern = re.compile(
            rf"\b{re.escape(name)}\b.{{0,40}}\b(was not included|was excluded|"
            rf"were not included|not selected)\b",
            re.IGNORECASE | re.DOTALL,
        )
        if pattern.search(joined):
            errors.append(f"text claims selected place '{name}' was excluded")

    if context.algorithm:
        for note in explanation.algorithm_notes:
            # If note invents a conflicting algorithm family
            note_u = note.upper()
            algo_u = context.algorithm.upper()
            if "NEAREST" in note_u and "DP" in algo_u and "NEAREST" not in algo_u:
                errors.append("algorithm_notes contradict route algorithm metadata")
            if "DP" in note_u and "BITMASK" in note_u and "NEAREST" in algo_u:
                errors.append("algorithm_notes contradict heuristic algorithm metadata")

    if not context.weather_available:
        for note in explanation.weather_notes:
            low = note.lower()
            if "unavailable" in low or "without weather" in low:
                continue
            if any(
                p in low
                for p in (
                    "moved to",
                    "rescheduled",
                    "precipitation",
                    "feels-like",
                    "cooler outdoors",
                    "forecast indicates",
                )
            ):
                errors.append(
                    "weather_notes invent weather optimization while "
                    "weather.available=false"
                )
                break

    if (
        context.feasible is False
        and "infeasible" not in explanation.overview.lower()
        and "perfectly feasible" in explanation.overview.lower()
    ):
        errors.append("overview claims feasibility contrary to plan")

    # Day numbers must exist in context if days were provided
    ctx_days = {
        int(d["day"])
        for d in (context.payload.get("schedule") or {}).get("days") or []
        if d.get("day") is not None
    }
    if ctx_days:
        for day in explanation.days:
            if day.day not in ctx_days:
                errors.append(f"days references unknown day number {day.day}")

    return errors
