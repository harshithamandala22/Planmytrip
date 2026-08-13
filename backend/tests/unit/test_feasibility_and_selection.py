from __future__ import annotations

import pytest

from app.algorithms.selection.knapsack import greedy_select, knapsack_select
from app.algorithms.selection.scoring import ScoringWeights
from app.algorithms.selection.selector import select_places
from app.domain.enums import PlacePriority
from app.domain.planning import (
    CandidateScoreBreakdown,
    RankedCandidate,
    TripConstraints,
    TripObjective,
)
from app.optimization.feasibility import FeasibilityEngine
from app.providers.places.demo_data import DEMO_PLACES

_BREAKDOWN = CandidateScoreBreakdown(
    interest=0.5,
    rating=0.8,
    popularity=0.6,
    proximity=0.7,
    priority_bonus=1.0,
    objective_bonus=0.1,
    travel_penalty=0.05,
    total=2.0,
)


@pytest.fixture
def engine() -> FeasibilityEngine:
    return FeasibilityEngine(price_level_cost_unit=250.0, default_visit_duration_minutes=60)


@pytest.fixture
def weights() -> ScoringWeights:
    return ScoringWeights(
        interest=0.35,
        rating=0.2,
        popularity=0.15,
        proximity=0.15,
        priority=0.15,
        price_level_cost_unit=250,
        default_visit_duration_minutes=60,
        travel_overhead_minutes_per_km=2.5,
    )


def test_must_visit_infeasible_when_exceeds_max_attractions(engine: FeasibilityEngine) -> None:
    must = list(DEMO_PLACES[:5])
    result = engine.evaluate_place_set(
        must,
        TripConstraints(max_attractions=3),
        treat_as_must_set=True,
    )
    assert result.feasible is False
    assert any(v.constraint.value == "MAX_ATTRACTIONS" for v in result.violations)
    assert result.relaxation_suggestions


def test_must_visit_retained_when_feasible(
    engine: FeasibilityEngine, weights: ScoringWeights
) -> None:
    origin = DEMO_PLACES[0]
    must = [DEMO_PLACES[1], DEMO_PLACES[2]]
    nice = [DEMO_PLACES[3], DEMO_PLACES[4], DEMO_PLACES[5]]
    result = select_places(
        origin=origin,
        must_visit=must,
        nice_to_have=nice,
        discovered=[],
        constraints=TripConstraints(max_attractions=4, max_budget=10000),
        objective=TripObjective.BALANCED,
        user_interests=["HISTORY"],
        matrix=None,
        feasibility=engine,
        weights=weights,
        ranking_top_n=40,
        knapsack_max_n=20,
    )
    assert result.feasible is True
    selected_ids = {s.place_id for s in result.selected}
    assert str(must[0].id) in selected_ids
    assert str(must[1].id) in selected_ids


def test_nice_preferred_over_discovered(
    engine: FeasibilityEngine, weights: ScoringWeights
) -> None:
    origin = DEMO_PLACES[0]
    must = [DEMO_PLACES[1]]
    nice = [DEMO_PLACES[2]]
    discovered = list(DEMO_PLACES[3:10])
    result = select_places(
        origin=origin,
        must_visit=must,
        nice_to_have=nice,
        discovered=discovered,
        constraints=TripConstraints(max_attractions=2, max_budget=20000),
        objective=TripObjective.BALANCED,
        user_interests=["HISTORY", "CULTURE"],
        matrix=None,
        feasibility=engine,
        weights=weights,
        ranking_top_n=40,
        knapsack_max_n=20,
    )
    selected = list(result.selected)
    assert len(selected) == 2
    assert selected[0].priority is PlacePriority.MUST_VISIT
    assert selected[1].priority is PlacePriority.NICE_TO_HAVE


def test_knapsack_respects_capacity() -> None:
    simple = [
        RankedCandidate(
            place_id=f"p{i}",
            place_name=f"P{i}",
            priority=PlacePriority.NICE_TO_HAVE,
            score=5.0 - i,
            breakdown=_BREAKDOWN,
            estimated_cost=100,
            visit_duration_minutes=40,
            approx_travel_overhead_minutes=10,
        )
        for i in range(5)
    ]
    picked = knapsack_select(simple, capacity_minutes=100, max_items=2)
    assert len(picked) <= 2
    total = sum(c.visit_duration_minutes + c.approx_travel_overhead_minutes for c in picked)
    assert total <= 100


def test_greedy_deterministic() -> None:
    candidates = [
        RankedCandidate(
            place_id="b",
            place_name="B",
            priority=PlacePriority.NICE_TO_HAVE,
            score=2.0,
            breakdown=_BREAKDOWN,
            estimated_cost=50,
            visit_duration_minutes=30,
            approx_travel_overhead_minutes=5,
        ),
        RankedCandidate(
            place_id="a",
            place_name="A",
            priority=PlacePriority.NICE_TO_HAVE,
            score=2.0,
            breakdown=_BREAKDOWN,
            estimated_cost=50,
            visit_duration_minutes=30,
            approx_travel_overhead_minutes=5,
        ),
    ]
    first, _ = greedy_select(
        candidates,
        remaining_attractions=1,
        remaining_budget=1000,
        remaining_visit_minutes=1000,
    )
    second, _ = greedy_select(
        candidates,
        remaining_attractions=1,
        remaining_budget=1000,
        remaining_visit_minutes=1000,
    )
    assert first[0].place_id == second[0].place_id


def test_budget_excludes_expensive_optional(
    engine: FeasibilityEngine, weights: ScoringWeights
) -> None:
    origin = DEMO_PLACES[0]
    must = [DEMO_PLACES[1]]  # cheap-ish
    # Phoenix Marketcity / Crocodile Bank are price_level 2
    expensive = [p for p in DEMO_PLACES if (p.price_level or 0) >= 2][:3]
    result = select_places(
        origin=origin,
        must_visit=must,
        nice_to_have=expensive,
        discovered=[],
        constraints=TripConstraints(max_budget=400, max_attractions=10),
        objective=TripObjective.BUDGET_FRIENDLY,
        user_interests=[],
        matrix=None,
        feasibility=engine,
        weights=weights,
        ranking_top_n=40,
        knapsack_max_n=20,
    )
    assert str(must[0].id) in {s.place_id for s in result.selected}
    # With tiny budget after must cost, many expensive optionals should be excluded
    assert len(result.excluded) >= 1
