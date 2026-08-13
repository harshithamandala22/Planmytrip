"""Constraint-aware candidate selection (before Phase 5 route ordering)."""

from __future__ import annotations

from collections.abc import Sequence

from app.algorithms.selection.knapsack import greedy_select, knapsack_select
from app.algorithms.selection.scoring import ScoringWeights, score_candidate
from app.domain.enums import PlacePriority
from app.domain.place import Place
from app.domain.planning import (
    ConstraintUsage,
    ExcludedPlaceInfo,
    ExclusionReasonCode,
    RankedCandidate,
    SelectedPlaceInfo,
    SelectionResult,
    TripConstraints,
    TripObjective,
)
from app.domain.route import RouteMatrix
from app.optimization.feasibility import FeasibilityEngine


def select_places(
    *,
    origin: Place,
    must_visit: Sequence[Place],
    nice_to_have: Sequence[Place],
    discovered: Sequence[Place],
    constraints: TripConstraints,
    objective: TripObjective,
    user_interests: Sequence[str],
    matrix: RouteMatrix | None,
    feasibility: FeasibilityEngine,
    weights: ScoringWeights,
    ranking_top_n: int,
    knapsack_max_n: int,
) -> SelectionResult:
    """Select attractions: MUST first, then optional via ranking + knapsack/greedy."""
    must_list = _dedupe_places(must_visit)
    nice_list = _dedupe_places(nice_to_have, exclude={str(p.id) for p in must_list})
    discovered_list = _dedupe_places(
        discovered,
        exclude={str(p.id) for p in must_list} | {str(p.id) for p in nice_list},
    )

    must_feasibility = feasibility.evaluate_place_set(
        must_list, constraints, treat_as_must_set=True
    )
    if not must_feasibility.feasible:
        return SelectionResult(
            feasible=False,
            selected=tuple(_to_selected(p, PlacePriority.MUST_VISIT, 0.0, feasibility) for p in must_list),
            excluded=(),
            feasibility=must_feasibility,
            budget=_usage(
                constraints.max_budget,
                sum(feasibility.place_cost(p) for p in must_list),
            ),
            attractions=_usage(constraints.max_attractions, len(must_list)),
            visit_duration=_usage(
                constraints.max_visit_duration_minutes,
                sum(feasibility.place_duration(p) for p in must_list),
            ),
            metadata={"stage": "must_visit_validation"},
        )

    origin_id = str(origin.id)
    must_ids = [str(p.id) for p in must_list]

    ranked_nice = [
        score_candidate(
            place,
            priority=PlacePriority.NICE_TO_HAVE,
            user_interests=user_interests,
            objective=objective,
            origin_id=origin_id,
            selected_ids=must_ids,
            matrix=matrix,
            weights=weights,
        )
        for place in nice_list
    ]
    ranked_discovered = [
        score_candidate(
            place,
            priority=PlacePriority.DISCOVERED,
            user_interests=user_interests,
            objective=objective,
            origin_id=origin_id,
            selected_ids=must_ids,
            matrix=matrix,
            weights=weights,
        )
        for place in discovered_list
    ]

    optional_ranked = sorted(
        [*ranked_nice, *ranked_discovered],
        key=lambda c: (
            0 if c.priority is PlacePriority.NICE_TO_HAVE else 1,
            -c.score,
            c.place_id,
        ),
    )

    truncated: list[RankedCandidate] = []
    excluded: list[ExcludedPlaceInfo] = []
    for index, candidate in enumerate(optional_ranked):
        if index < ranking_top_n:
            truncated.append(candidate)
        else:
            excluded.append(
                ExcludedPlaceInfo(
                    place_id=candidate.place_id,
                    place_name=candidate.place_name,
                    priority=candidate.priority,
                    reason_code=ExclusionReasonCode.NOT_IN_TOP_CANDIDATES,
                    reason="Outside the configured top-candidate ranking window.",
                    score=candidate.score,
                )
            )

    if objective is TripObjective.RELAXED:
        # Prefer fewer, higher-quality options.
        truncated = truncated[: max(0, min(len(truncated), 4))]

    remaining_attractions = _remaining_int(constraints.max_attractions, len(must_list))
    remaining_budget = _remaining_float(
        constraints.max_budget,
        sum(feasibility.place_cost(p) for p in must_list),
    )
    remaining_visit = _remaining_int(
        constraints.max_visit_duration_minutes,
        sum(feasibility.place_duration(p) for p in must_list),
    )

    if remaining_attractions is not None and remaining_attractions <= 0:
        for candidate in truncated:
            excluded.append(
                ExcludedPlaceInfo(
                    place_id=candidate.place_id,
                    place_name=candidate.place_name,
                    priority=candidate.priority,
                    reason_code=ExclusionReasonCode.MAX_ATTRACTIONS,
                    reason="Adding it would exceed the maximum attraction limit.",
                    score=candidate.score,
                )
            )
        selected_optional: list[RankedCandidate] = []
        method = "no_optional_slots"
    elif len(truncated) <= knapsack_max_n and remaining_visit is not None and remaining_visit > 0:
        knapsack_picked = knapsack_select(
            truncated,
            capacity_minutes=remaining_visit,
            max_items=remaining_attractions,
        )
        selected_optional, more_rejected = _enforce_secondary(
            knapsack_picked,
            all_candidates=truncated,
            remaining_budget=remaining_budget,
            remaining_attractions=remaining_attractions,
        )
        for candidate in more_rejected:
            excluded.append(_exclusion_for_capacity(candidate, remaining_budget, remaining_attractions))
        # Candidates not chosen by knapsack
        picked_ids = {c.place_id for c in selected_optional}
        for candidate in truncated:
            if candidate.place_id not in picked_ids and all(
                e.place_id != candidate.place_id for e in excluded
            ):
                excluded.append(
                    ExcludedPlaceInfo(
                        place_id=candidate.place_id,
                        place_name=candidate.place_name,
                        priority=candidate.priority,
                        reason_code=ExclusionReasonCode.LOWER_SCORE,
                        reason=(
                            "Lower preference utility than other candidates under "
                            "visit-time / attraction capacity."
                        ),
                        score=candidate.score,
                    )
                )
        method = "knapsack"
    else:
        selected_optional, rejected = greedy_select(
            truncated,
            remaining_attractions=remaining_attractions,
            remaining_budget=remaining_budget,
            remaining_visit_minutes=remaining_visit,
        )
        for candidate in rejected:
            excluded.append(_exclusion_for_capacity(candidate, remaining_budget, remaining_attractions))
        method = "greedy"

    selected_infos = [
        *[_to_selected(p, PlacePriority.MUST_VISIT, 0.0, feasibility) for p in must_list],
        *[
            SelectedPlaceInfo(
                place_id=c.place_id,
                place_name=c.place_name,
                priority=c.priority,
                score=c.score,
                estimated_cost=c.estimated_cost,
                visit_duration_minutes=c.visit_duration_minutes,
            )
            for c in selected_optional
        ],
    ]

    place_by_id: dict[str, Place] = {
        str(p.id): p for p in [*must_list, *nice_list, *discovered_list]
    }
    selected_places = [place_by_id[s.place_id] for s in selected_infos if s.place_id in place_by_id]
    final_feasibility = feasibility.evaluate_place_set(selected_places, constraints)

    total_cost = sum(s.estimated_cost for s in selected_infos)
    total_duration = sum(s.visit_duration_minutes for s in selected_infos)

    return SelectionResult(
        feasible=final_feasibility.feasible,
        selected=tuple(selected_infos),
        excluded=tuple(excluded),
        feasibility=final_feasibility,
        budget=_usage(constraints.max_budget, round(total_cost, 2)),
        attractions=_usage(constraints.max_attractions, len(selected_infos)),
        visit_duration=_usage(constraints.max_visit_duration_minutes, total_duration),
        metadata={
            "method": method,
            "optional_ranked": len(optional_ranked),
            "optional_considered": len(truncated),
            "optional_selected": len(selected_optional),
        },
    )


def _dedupe_places(
    places: Sequence[Place],
    exclude: set[str] | None = None,
) -> list[Place]:
    exclude = exclude or set()
    out: list[Place] = []
    seen: set[str] = set()
    for place in places:
        pid = str(place.id)
        if pid in exclude or pid in seen:
            continue
        seen.add(pid)
        out.append(place)
    return out


def _to_selected(
    place: Place,
    priority: PlacePriority,
    score: float,
    feasibility: FeasibilityEngine,
) -> SelectedPlaceInfo:
    return SelectedPlaceInfo(
        place_id=str(place.id),
        place_name=place.name,
        priority=priority,
        score=score,
        estimated_cost=round(feasibility.place_cost(place), 2),
        visit_duration_minutes=feasibility.place_duration(place),
    )


def _usage(limit: float | int | None, used: float | int | None) -> ConstraintUsage:
    return ConstraintUsage(limit=limit, used=used)


def _remaining_int(limit: int | None, used: int) -> int | None:
    if limit is None:
        return None
    return max(0, limit - used)


def _remaining_float(limit: float | None, used: float) -> float | None:
    if limit is None:
        return None
    return max(0.0, limit - used)


def _enforce_secondary(
    picked: list[RankedCandidate],
    *,
    all_candidates: list[RankedCandidate],
    remaining_budget: float | None,
    remaining_attractions: int | None,
) -> tuple[list[RankedCandidate], list[RankedCandidate]]:
    ordered = sorted(picked, key=lambda c: c.score, reverse=True)
    kept: list[RankedCandidate] = []
    rejected: list[RankedCandidate] = []
    budget_left = remaining_budget
    slots = remaining_attractions
    for candidate in ordered:
        if slots is not None and len(kept) >= slots:
            rejected.append(candidate)
            continue
        if budget_left is not None and candidate.estimated_cost > budget_left + 1e-9:
            rejected.append(candidate)
            continue
        kept.append(candidate)
        if budget_left is not None:
            budget_left -= candidate.estimated_cost
    _ = all_candidates
    return kept, rejected


def _exclusion_for_capacity(
    candidate: RankedCandidate,
    remaining_budget: float | None,
    remaining_attractions: int | None,
) -> ExcludedPlaceInfo:
    if remaining_attractions is not None and remaining_attractions <= 0:
        code = ExclusionReasonCode.MAX_ATTRACTIONS
        reason = "Adding it would exceed the maximum attraction limit."
    elif remaining_budget is not None and candidate.estimated_cost > remaining_budget + 1e-9:
        code = ExclusionReasonCode.MAX_BUDGET
        reason = "Adding it would exceed the remaining budget."
    elif candidate.approx_travel_overhead_minutes >= 90:
        code = ExclusionReasonCode.TRAVEL_OVERHEAD
        reason = "Would require excessive additional travel relative to other candidates."
    else:
        code = ExclusionReasonCode.MAX_VISIT_DURATION
        reason = "Would exceed available visit / travel time capacity."
    return ExcludedPlaceInfo(
        place_id=candidate.place_id,
        place_name=candidate.place_name,
        priority=candidate.priority,
        reason_code=code,
        reason=reason,
        score=candidate.score,
    )
