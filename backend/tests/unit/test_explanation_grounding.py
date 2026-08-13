"""Fact-grounding validation for Phase 10 explanations."""

from __future__ import annotations

from app.domain.explanation import (
    ExclusionExplanation,
    ItineraryExplanation,
    ItineraryExplanationContext,
    PlaceExplanation,
)
from app.services.explanation_fallback import build_deterministic_explanation
from app.services.explanation_grounding import validate_explanation_grounding


def _context(**overrides: object) -> ItineraryExplanationContext:
    base = ItineraryExplanationContext(
        payload={
            "feasible": True,
            "objective": "BALANCED",
            "selection": {
                "selected": [
                    {
                        "place_id": "marina",
                        "place_name": "Marina Beach",
                        "priority": "MUST_VISIT",
                    }
                ],
                "excluded": [
                    {
                        "place_id": "dak",
                        "place_name": "DakshinaChitra",
                        "reason": "Exceeded travel",
                        "reason_code": "MAX_TOTAL_TRAVEL_TIME",
                    }
                ],
                "metadata": {},
            },
            "route": {"algorithm": "DP_BITMASK", "optimal": True, "route": ["marina"]},
            "schedule": {
                "days": [{"day": 1, "date": "2026-08-15", "stop_names": ["Marina Beach"]}],
                "stops": [
                    {
                        "place_id": "marina",
                        "place_name": "Marina Beach",
                        "arrival": "2026-08-15T17:00",
                        "scheduling_reason": "Scheduled within opening hours.",
                    }
                ],
                "metadata": {"scheduler_algorithm": "GREEDY_DAY_PACK_EARLIEST_FEASIBLE"},
            },
            "weather": {"available": True, "reschedule_count": 0},
        },
        selected_place_ids=frozenset({"marina"}),
        excluded_place_ids=frozenset({"dak"}),
        must_visit_ids=frozenset({"marina"}),
        place_names_by_id={"marina": "Marina Beach", "dak": "DakshinaChitra"},
        scheduled_arrivals={"marina": "2026-08-15T17:00"},
        route_order=("marina",),
        algorithm="DP_BITMASK",
        optimal=True,
        weather_available=True,
        feasible=True,
        objective="BALANCED",
    )
    if not overrides:
        return base
    data = {**base.__dict__, **overrides}
    return ItineraryExplanationContext(**data)  # type: ignore[arg-type]


def test_detects_selected_place_claimed_excluded() -> None:
    ctx = _context()
    explanation = ItineraryExplanation(
        overview="Marina Beach was excluded from the trip.",
        exclusions=(
            ExclusionExplanation(
                place_id="marina",
                place_name="Marina Beach",
                reason="left out",
            ),
        ),
    )
    errors = validate_explanation_grounding(explanation, ctx)
    assert errors


def test_detects_wrong_algorithm_family() -> None:
    ctx = _context()
    explanation = ItineraryExplanation(
        overview="Trip overview.",
        algorithm_notes=(
            "The planner used nearest neighbor because DP was too large.",
        ),
    )
    errors = validate_explanation_grounding(explanation, ctx)
    assert any("algorithm" in e.lower() for e in errors)


def test_detects_weather_invention_when_unavailable() -> None:
    base = _context()
    payload = dict(base.payload)
    payload["weather"] = {"available": False, "reschedule_count": 0}
    ctx = ItineraryExplanationContext(
        payload=payload,
        selected_place_ids=base.selected_place_ids,
        excluded_place_ids=base.excluded_place_ids,
        must_visit_ids=base.must_visit_ids,
        place_names_by_id=base.place_names_by_id,
        scheduled_arrivals=base.scheduled_arrivals,
        route_order=base.route_order,
        algorithm=base.algorithm,
        optimal=base.optimal,
        weather_available=False,
        feasible=base.feasible,
        objective=base.objective,
    )
    explanation = ItineraryExplanation(
        overview="Trip overview.",
        weather_notes=(
            "Marina Beach was moved to 17:00 because precipitation was lower.",
        ),
    )
    errors = validate_explanation_grounding(explanation, ctx)
    assert errors


def test_fallback_uses_real_context_not_fake_itinerary() -> None:
    ctx = _context()
    explanation = build_deterministic_explanation(ctx, is_demo=True)
    assert "Marina Beach" in explanation.overview or any(
        "Marina" in p.place_name for p in explanation.place_reasons
    )
    assert explanation.metadata.used_fallback is True
    assert any(e.place_id == "dak" for e in explanation.exclusions)
    assert "DP_BITMASK" in explanation.algorithm_notes[0]


def test_place_reason_for_unknown_id_fails() -> None:
    ctx = _context()
    explanation = ItineraryExplanation(
        overview="ok",
        place_reasons=(
            PlaceExplanation(
                place_id="invented",
                place_name="Invented Pier",
                reason="Great views",
            ),
        ),
    )
    errors = validate_explanation_grounding(explanation, ctx)
    assert any("unknown" in e.lower() or "non-selected" in e.lower() for e in errors)
