"""Configurable candidate scoring for optional places."""

from __future__ import annotations

import math
from collections.abc import Sequence
from dataclasses import dataclass

from app.algorithms.selection.interest import interest_match_score
from app.domain.enums import PlacePriority
from app.domain.place import Place
from app.domain.planning import (
    CandidateScoreBreakdown,
    RankedCandidate,
    TripObjective,
)
from app.domain.route import RouteMatrix


@dataclass(frozen=True, slots=True)
class ScoringWeights:
    interest: float
    rating: float
    popularity: float
    proximity: float
    priority: float
    price_level_cost_unit: float
    default_visit_duration_minutes: int
    travel_overhead_minutes_per_km: float


def estimate_place_cost(place: Place, *, price_level_cost_unit: float) -> float:
    """Approximate visit cost from provider price_level (explicitly approximate)."""
    if place.price_level is None:
        return price_level_cost_unit  # unknown → mid-low estimate
    return float(place.price_level) * price_level_cost_unit


def visit_duration_minutes(place: Place, *, default_minutes: int) -> int:
    return int(place.estimated_visit_duration_minutes or default_minutes)


def approx_travel_overhead_minutes(
    place: Place,
    *,
    origin_id: str,
    selected_ids: list[str],
    matrix: RouteMatrix | None,
    minutes_per_km: float,
) -> float:
    """Lower-bound-ish travel overhead from origin / selected set."""
    place_id = str(place.id)
    if matrix is not None:
        best = math.inf
        for other in [origin_id, *selected_ids]:
            if other == place_id:
                continue
            leg = matrix.leg(other, place_id)
            if leg is not None:
                best = min(best, float(leg.travel_time_minutes))
        if not math.isinf(best):
            return best

    # Fallback: haversine-free zero when no matrix edge (treated as unknown).
    return 0.0 if minutes_per_km <= 0 else 15.0


def _objective_bonus(objective: TripObjective, place: Place, estimated_cost: float) -> float:
    rating = (place.rating or 3.0) / 5.0
    popularity = place.popularity or 0.4
    duration = place.estimated_visit_duration_minutes or 60
    if objective is TripObjective.MAXIMUM_EXPERIENCES:
        return 0.15 * popularity + 0.05
    if objective is TripObjective.BUDGET_FRIENDLY:
        # Prefer cheaper places.
        return max(0.0, 0.25 - (estimated_cost / 5000.0))
    if objective is TripObjective.RELAXED:
        # Prefer higher quality, shorter visits.
        return 0.2 * rating - min(0.15, duration / 600.0)
    if objective is TripObjective.MINIMUM_TRAVEL:
        return 0.05 * rating
    # BALANCED
    return 0.1 * rating + 0.05 * popularity


def _priority_bonus(priority: PlacePriority) -> float:
    if priority is PlacePriority.NICE_TO_HAVE:
        return 1.0
    if priority is PlacePriority.DISCOVERED:
        return 0.35
    return 0.0  # MUST_VISIT not scored as optional


def score_candidate(
    place: Place,
    *,
    priority: PlacePriority,
    user_interests: Sequence[str],
    objective: TripObjective,
    origin_id: str,
    selected_ids: list[str],
    matrix: RouteMatrix | None,
    weights: ScoringWeights,
) -> RankedCandidate:
    interest = interest_match_score(user_interests, place.categories)
    rating = (place.rating or 0.0) / 5.0
    popularity = place.popularity or 0.0
    overhead = approx_travel_overhead_minutes(
        place,
        origin_id=origin_id,
        selected_ids=selected_ids,
        matrix=matrix,
        minutes_per_km=weights.travel_overhead_minutes_per_km,
    )
    # Proximity: lower overhead → higher score (cap at 120 minutes).
    proximity = max(0.0, 1.0 - min(overhead, 120.0) / 120.0)
    priority_bonus = _priority_bonus(priority)
    estimated_cost = estimate_place_cost(
        place, price_level_cost_unit=weights.price_level_cost_unit
    )
    objective_bonus = _objective_bonus(objective, place, estimated_cost)
    travel_penalty = min(0.35, overhead / 240.0)

    total = (
        weights.interest * interest
        + weights.rating * rating
        + weights.popularity * popularity
        + weights.proximity * proximity
        + weights.priority * priority_bonus
        + objective_bonus
        - travel_penalty
    )
    if objective is TripObjective.MINIMUM_TRAVEL:
        total -= travel_penalty
    if objective is TripObjective.RELAXED:
        total -= 0.5 * travel_penalty

    duration = visit_duration_minutes(
        place, default_minutes=weights.default_visit_duration_minutes
    )
    breakdown = CandidateScoreBreakdown(
        interest=round(interest, 4),
        rating=round(rating, 4),
        popularity=round(popularity, 4),
        proximity=round(proximity, 4),
        priority_bonus=round(priority_bonus, 4),
        objective_bonus=round(objective_bonus, 4),
        travel_penalty=round(travel_penalty, 4),
        total=round(total, 4),
    )
    return RankedCandidate(
        place_id=str(place.id),
        place_name=place.name,
        priority=priority,
        score=round(total, 4),
        breakdown=breakdown,
        estimated_cost=round(estimated_cost, 2),
        visit_duration_minutes=duration,
        approx_travel_overhead_minutes=round(overhead, 2),
    )
