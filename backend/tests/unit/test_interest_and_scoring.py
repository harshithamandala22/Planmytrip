from __future__ import annotations

from app.algorithms.selection.interest import interest_match_score, normalize_interests
from app.algorithms.selection.scoring import ScoringWeights, score_candidate
from app.domain.enums import PlacePriority
from app.domain.planning import TripObjective
from app.providers.places.demo_data import DEMO_PLACES


def test_interest_match_history_culture() -> None:
    score = interest_match_score(
        ["HISTORY", "CULTURE"],
        ["history", "architecture", "landmark"],
    )
    assert score == 0.5  # HISTORY hits, CULTURE misses


def test_normalize_interests_dedupes() -> None:
    assert normalize_interests(["history", "HISTORY", "food"]) == ("HISTORY", "FOOD")


def test_nice_to_have_scores_higher_than_discovered() -> None:
    place = next(p for p in DEMO_PLACES if "museum" in p.categories)
    weights = ScoringWeights(
        interest=0.35,
        rating=0.2,
        popularity=0.15,
        proximity=0.15,
        priority=0.15,
        price_level_cost_unit=250,
        default_visit_duration_minutes=60,
        travel_overhead_minutes_per_km=2.5,
    )
    nice = score_candidate(
        place,
        priority=PlacePriority.NICE_TO_HAVE,
        user_interests=["HISTORY", "CULTURE"],
        objective=TripObjective.BALANCED,
        origin_id=str(DEMO_PLACES[0].id),
        selected_ids=[],
        matrix=None,
        weights=weights,
    )
    discovered = score_candidate(
        place,
        priority=PlacePriority.DISCOVERED,
        user_interests=["HISTORY", "CULTURE"],
        objective=TripObjective.BALANCED,
        origin_id=str(DEMO_PLACES[0].id),
        selected_ids=[],
        matrix=None,
        weights=weights,
    )
    assert nice.score > discovered.score
