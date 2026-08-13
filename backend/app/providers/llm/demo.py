"""Deterministic DemoLLMProvider — no API key required.

Parses a small set of known example phrases into structured preferences.
Clearly identified as demo behavior via ``is_demo=True``.
"""

from __future__ import annotations

import re
import time
from typing import Any, cast

from app.domain.llm_preferences import LLMRawExtraction


def _empty_payload() -> dict[str, object]:
    return {
        "interests": [],
        "walking_tolerance": None,
        "travel_pace": None,
        "preferred_hours": [],
        "avoided_hours": [],
        "avoid_outdoor": [],
        "preferred_dayparts": [],
        "avoided_dayparts": [],
        "indoor_outdoor_preference": None,
        "max_daily_travel_time_minutes": None,
        "max_daily_distance_km": None,
        "max_attractions": None,
        "max_budget": None,
        "budget_preference": None,
        "objective": None,
        "break_frequency": None,
        "rain_sensitivity": None,
        "heat_sensitivity": None,
    }


class DemoLLMProvider:
    """Keyword/heuristic extractor for portfolio demos without an LLM API key."""

    def __init__(self, *, model: str = "demo-llm-v1") -> None:
        self._model = model

    @property
    def name(self) -> str:
        return "demo"

    @property
    def model(self) -> str:
        return self._model

    @property
    def is_demo(self) -> bool:
        return True

    @property
    def is_available(self) -> bool:
        return True

    async def extract_preferences(
        self,
        *,
        user_text: str,
        messages: list[dict[str, str]],
        json_schema: dict[str, object],
    ) -> LLMRawExtraction:
        del messages, json_schema  # demo ignores chat scaffolding; uses raw text
        started = time.perf_counter()
        payload = parse_demo_preferences(user_text)
        latency_ms = int((time.perf_counter() - started) * 1000)
        return LLMRawExtraction(
            payload=payload,
            provider=self.name,
            model=self.model,
            latency_ms=latency_ms,
            is_demo=True,
        )

    async def generate_explanation(
        self,
        *,
        context: dict[str, object],
        messages: list[dict[str, str]],
        json_schema: dict[str, object],
    ) -> LLMRawExtraction:
        """Build a deterministic structured explanation from the real context."""
        del messages, json_schema
        from app.domain.explanation import ItineraryExplanationContext
        from app.services.explanation_fallback import build_deterministic_explanation

        started = time.perf_counter()
        # Reconstruct minimal grounding sets from context payload
        selection = cast(dict[str, Any], context.get("selection") or {})
        selected = cast(list[dict[str, Any]], selection.get("selected") or [])
        excluded = cast(list[dict[str, Any]], selection.get("excluded") or [])
        schedule = cast(dict[str, Any], context.get("schedule") or {})
        route = cast(dict[str, Any], context.get("route") or {})
        weather = cast(dict[str, Any], context.get("weather") or {})
        names = {
            str(p.get("place_id")): str(p.get("place_name") or p.get("place_id"))
            for p in selected + excluded
            if p.get("place_id")
        }
        arrivals = {
            str(s.get("place_id")): str(s.get("arrival"))
            for s in cast(list[dict[str, Any]], schedule.get("stops") or [])
            if s.get("place_id") and s.get("arrival")
        }
        ctx = ItineraryExplanationContext(
            payload=dict(context),
            selected_place_ids=frozenset(
                str(p.get("place_id")) for p in selected if p.get("place_id")
            ),
            excluded_place_ids=frozenset(
                str(p.get("place_id")) for p in excluded if p.get("place_id")
            ),
            must_visit_ids=frozenset(
                str(p.get("place_id"))
                for p in selected
                if p.get("priority") == "MUST_VISIT" and p.get("place_id")
            ),
            place_names_by_id=names,
            scheduled_arrivals=arrivals,
            route_order=tuple(str(x) for x in list(route.get("route") or [])),
            algorithm=str(route["algorithm"]) if route.get("algorithm") else None,
            optimal=bool(route["optimal"]) if route.get("optimal") is not None else None,
            weather_available=bool(weather.get("available")),
            feasible=bool(context.get("feasible", True)),
            objective=str(context["objective"]) if context.get("objective") else None,
        )
        explanation = build_deterministic_explanation(
            ctx,
            provider=self.name,
            model=self.model,
            llm_available=True,
            failure_type=None,
            is_demo=True,
        )
        payload: dict[str, object] = {
            "overview": explanation.overview,
            "days": [
                {
                    "day": d.day,
                    "date": d.date,
                    "summary": d.summary,
                    "highlights": list(d.highlights),
                }
                for d in explanation.days
            ],
            "place_reasons": [
                {
                    "place_id": p.place_id,
                    "place_name": p.place_name,
                    "reason": p.reason,
                    "bullets": list(p.bullets),
                }
                for p in explanation.place_reasons
            ],
            "selection_explanations": [
                {
                    "place_id": p.place_id,
                    "place_name": p.place_name,
                    "reason": p.reason,
                    "bullets": list(p.bullets),
                }
                for p in explanation.selection_explanations
            ],
            "exclusions": [
                {
                    "place_id": e.place_id,
                    "place_name": e.place_name,
                    "reason": e.reason,
                    "reason_code": e.reason_code,
                }
                for e in explanation.exclusions
            ],
            "tradeoffs": list(explanation.tradeoffs),
            "weather_notes": list(explanation.weather_notes),
            "scheduling_notes": list(explanation.scheduling_notes),
            "algorithm_notes": list(explanation.algorithm_notes),
        }
        latency_ms = int((time.perf_counter() - started) * 1000)
        return LLMRawExtraction(
            payload=payload,
            provider=self.name,
            model=self.model,
            latency_ms=latency_ms,
            is_demo=True,
        )


def parse_demo_preferences(text: str) -> dict[str, object]:
    """Deterministic mapping used by DemoLLMProvider and unit tests."""
    payload = _empty_payload()
    lower = text.lower()

    interests: list[str] = []
    interest_map = (
        (("history", "heritage", "museum", "museums"), "HISTORY"),
        (("beach", "beaches", "sea"), "BEACH"),
        (("food", "cuisine", "restaurants", "culinary"), "FOOD"),
        (("culture", "cultural", "temple", "temples"), "CULTURE"),
        (("nature", "park", "parks", "outdoors"), "NATURE"),
        (("shopping", "market"), "SHOPPING"),
        (("art", "gallery"), "ART"),
        (("architecture",), "ARCHITECTURE"),
        (("family", "kids", "children"), "FAMILY"),
    )
    for keys, token in interest_map:
        if any(k in lower for k in keys):
            if (
                token == "HISTORY"
                and ("museum" in lower or "museums" in lower)
                and "MUSEUM" not in interests
            ):
                interests.append("MUSEUM")
            if token not in interests:
                interests.append(token)
    # temples → CULTURE already; also TEMPLE when temple mentioned
    if ("temple" in lower or "temples" in lower) and "TEMPLE" not in interests:
        interests.append("TEMPLE")
    payload["interests"] = interests

    if any(
        p in lower
        for p in (
            "don't want too much walking",
            "dont want too much walking",
            "avoid too much walking",
            "not too much walking",
            "low walking",
            "don't make me walk",
            "dont make me walk",
            "parents",
            "elderly",
        )
    ):
        payload["walking_tolerance"] = "LOW"

    if any(
        p in lower
        for p in (
            "relaxed",
            "relaxing",
            "take it easy",
            "with my parents",
            "elderly parents",
        )
    ):
        payload["travel_pace"] = "RELAXED"
        payload["objective"] = "RELAXED"

    if any(
        p in lower
        for p in (
            "lots of things",
            "see everything",
            "as many",
            "pack a lot",
            "maximum experiences",
        )
    ):
        payload["objective"] = "MAXIMUM_EXPERIENCES"
        payload["travel_pace"] = "PACKED"

    if any(
        p in lower for p in ("keep it cheap", "budget", "inexpensive", "affordable")
    ) and "₹" not in text and "rs" not in lower and "rupee" not in lower:
        payload["budget_preference"] = "BUDGET_FRIENDLY"
        if payload["objective"] is None:
            payload["objective"] = "BUDGET_FRIENDLY"

    budget_match = re.search(
        r"(?:₹|rs\.?\s*|inr\s*|rupees?\s*)\s*([0-9]{3,7})",
        lower,
        flags=re.IGNORECASE,
    )
    if not budget_match:
        budget_match = re.search(
            r"budget\s+of\s+(?:₹|rs\.?\s*)?\s*([0-9]{3,7})",
            lower,
        )
    if budget_match:
        payload["max_budget"] = float(budget_match.group(1))

    travel_match = re.search(
        r"(?:below|under|less than|max(?:imum)?)\s+(\d{2,3})\s*minutes",
        lower,
    )
    if travel_match:
        payload["max_daily_travel_time_minutes"] = float(travel_match.group(1))

    # Outdoor afternoon / noon–4 style avoids
    if "outdoor" in lower and any(
        p in lower for p in ("afternoon", "noon", "12", "12 pm", "12pm", "4 pm", "4pm")
    ):
        start, end = "12:00", "16:00"
        clock = re.search(
            r"(?:from\s+)?(\d{1,2})\s*(?::\s*(\d{2}))?\s*(am|pm)?"
            r".{0,20}?(?:to|until|-|–)\s*"
            r"(\d{1,2})\s*(?::\s*(\d{2}))?\s*(am|pm)?",
            lower,
        )
        if clock:
            start = _to_hhmm(int(clock.group(1)), clock.group(2), clock.group(3))
            end = _to_hhmm(
                int(clock.group(4)),
                clock.group(5),
                clock.group(6),
                afternoon_context=True,
            )
            # "12 to 4" without am/pm means 12:00–16:00
            if end <= start:
                end_h = int(end[:2]) + 12
                if end_h < 24:
                    end = f"{end_h:02d}:{end[3:]}"
        elif "noon" in lower and ("4" in lower or "four" in lower):
            start, end = "12:00", "16:00"
        payload["avoid_outdoor"] = [{"start": start, "end": end}]
        payload["avoided_hours"] = [{"start": start, "end": end}]

    if "don't mind rain" in lower or "dont mind rain" in lower or "rain is fine" in lower:
        payload["rain_sensitivity"] = "LOW"
    elif "hate" in lower and "rain" in lower:
        payload["rain_sensitivity"] = "HIGH"

    if any(
        p in lower
        for p in (
            "hate being outside in the heat",
            "hate the heat",
            "avoid heat",
            "too hot",
        )
    ):
        payload["heat_sensitivity"] = "HIGH"

    if "pleasant" in lower and "outdoor" in lower:
        payload["indoor_outdoor_preference"] = "OUTDOOR"

    if any(p in lower for p in ("elderly parents", "with my parents", "parents")):
        payload["break_frequency"] = "HIGH"
        if payload["walking_tolerance"] is None:
            payload["walking_tolerance"] = "LOW"
        if payload["travel_pace"] is None:
            payload["travel_pace"] = "RELAXED"

    if "morning" in lower and "prefer" in lower:
        payload["preferred_dayparts"] = ["morning"]

    return payload


def _to_hhmm(
    hour: int,
    minute_s: str | None,
    ampm: str | None,
    *,
    afternoon_context: bool = False,
) -> str:
    minute = int(minute_s) if minute_s else 0
    if ampm == "pm" and hour < 12:
        hour += 12
    elif ampm == "am" and hour == 12:
        hour = 0
    elif ampm is None and afternoon_context and 1 <= hour <= 7:
        hour += 12
    return f"{hour:02d}:{minute:02d}"
