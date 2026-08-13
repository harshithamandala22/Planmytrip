"""Trip planning pipeline: select places, then order via Phase 5.

```text
Input → classify priorities → validate MUST → rank optional → select
     → route matrix → multi-stop optimize → validate route → adjust
```
"""

from __future__ import annotations

from app.algorithms.graph.types import WeightType
from app.algorithms.selection.interest import interest_match_score, normalize_interests
from app.algorithms.selection.scoring import ScoringWeights
from app.algorithms.selection.selector import select_places
from app.config import Settings, get_settings
from app.core.exceptions import InfeasiblePlanError, NotFoundError, ValidationAppError
from app.core.logging import get_logger
from app.domain.enums import PlacePriority
from app.domain.multi_stop import MultiStopAlgorithmName, TourType
from app.domain.place import Place
from app.domain.planning import (
    ConstraintUsage,
    ExcludedPlaceInfo,
    ExclusionReasonCode,
    FeasibilityResult,
    SelectionResult,
    TripConstraints,
    TripObjective,
    TripPlanResult,
)
from app.domain.route import RouteMatrix
from app.optimization.feasibility import FeasibilityEngine
from app.providers.places.base import PlaceProvider
from app.providers.places.demo_data import DEMO_PLACES
from app.providers.routes.base import RouteProvider
from app.services.route_optimization_service import RouteOptimizationService

logger = get_logger(__name__)


class TripPlanningService:
    def __init__(
        self,
        place_provider: PlaceProvider,
        route_provider: RouteProvider,
        route_optimization: RouteOptimizationService,
        settings: Settings | None = None,
    ) -> None:
        self._place_provider = place_provider
        self._route_provider = route_provider
        self._route_optimization = route_optimization
        self._settings = settings or get_settings()
        self._feasibility = FeasibilityEngine(
            price_level_cost_unit=self._settings.price_level_cost_unit,
            default_visit_duration_minutes=self._settings.default_visit_duration_minutes,
        )

    async def plan(
        self,
        *,
        origin: str,
        must_visit: list[str] | None = None,
        nice_to_have: list[str] | None = None,
        discovered: list[str] | None = None,
        destination: str | None = None,
        constraints: TripConstraints | None = None,
        objective: TripObjective | str = TripObjective.BALANCED,
        interests: list[str] | None = None,
        tour_type: TourType | str = TourType.OPEN,
        algorithm: MultiStopAlgorithmName | str = MultiStopAlgorithmName.AUTO,
        discover_additional: bool = False,
    ) -> TripPlanResult:
        obj = TripObjective(str(objective).upper())
        tour = TourType(str(tour_type).upper())
        cons = constraints or TripConstraints()
        interest_list = list(interests or [])

        must_refs = list(must_visit or [])
        nice_refs = list(nice_to_have or [])
        discovered_refs = list(discovered or [])

        if discover_additional and self._place_provider.name == "demo":
            discovered_refs.extend(
                self._discover_demo_candidates(
                    known_refs=[*must_refs, *nice_refs, *discovered_refs, origin],
                    interests=interest_list,
                )
            )

        all_refs = [origin, *must_refs, *nice_refs, *discovered_refs]
        if destination and tour is TourType.OPEN:
            all_refs.append(destination)

        places = await self._resolve_many(all_refs)
        by_ref = self._index_places(places)

        origin_place = self._require_ref(origin, by_ref)
        must_places = [self._require_ref(r, by_ref) for r in must_refs]
        nice_places = [self._require_ref(r, by_ref) for r in nice_refs]
        discovered_places = [self._require_ref(r, by_ref) for r in discovered_refs]
        dest_place = (
            self._require_ref(destination, by_ref)
            if destination and tour is TourType.OPEN
            else None
        )

        matrix = await self._matrix_for(places)
        weights = ScoringWeights(
            interest=self._settings.score_weight_interest,
            rating=self._settings.score_weight_rating,
            popularity=self._settings.score_weight_popularity,
            proximity=self._settings.score_weight_proximity,
            priority=self._settings.score_weight_priority,
            price_level_cost_unit=self._settings.price_level_cost_unit,
            default_visit_duration_minutes=self._settings.default_visit_duration_minutes,
            travel_overhead_minutes_per_km=self._settings.travel_overhead_minutes_per_km,
        )

        selection = select_places(
            origin=origin_place,
            must_visit=must_places,
            nice_to_have=nice_places,
            discovered=discovered_places,
            constraints=cons,
            objective=obj,
            user_interests=interest_list,
            matrix=matrix,
            feasibility=self._feasibility,
            weights=weights,
            ranking_top_n=self._settings.candidate_ranking_top_n,
            knapsack_max_n=self._settings.selection_knapsack_max_n,
        )

        if (
            selection.metadata.get("stage") == "must_visit_validation"
            and not selection.feasible
        ):
            raise InfeasiblePlanError(
                selection.feasibility.violations[0].explanation
                if selection.feasibility.violations
                else "The MUST VISIT set is infeasible under current hard constraints.",
                details={
                    "violations": [
                        {
                            "constraint": v.constraint.value,
                            "limit": v.limit,
                            "actual": v.actual,
                            "explanation": v.explanation,
                        }
                        for v in selection.feasibility.violations
                    ],
                    "relaxation_suggestions": list(
                        selection.feasibility.relaxation_suggestions
                    ),
                },
            )

        place_by_id = {str(p.id): p for p in places}
        selected = list(selection.selected)
        excluded = list(selection.excluded)

        route, selected, excluded, adjustments = await self._optimize_with_repair(
            origin_place=origin_place,
            dest_place=dest_place,
            selected=selected,
            excluded=excluded,
            place_by_id=place_by_id,
            constraints=cons,
            objective=obj,
            tour=tour,
            algorithm=algorithm,
        )

        selected_places = [
            place_by_id[s.place_id] for s in selected if s.place_id in place_by_id
        ]
        route_feasibility = self._feasibility.evaluate_route(
            route, cons, selected_places
        )
        place_feasibility = self._feasibility.evaluate_place_set(selected_places, cons)
        combined_feasible = (
            route.feasible and route_feasibility.feasible and place_feasibility.feasible
        )
        active_feasibility = (
            route_feasibility if not route_feasibility.feasible else place_feasibility
        )

        final_selection = SelectionResult(
            feasible=combined_feasible,
            selected=tuple(selected),
            excluded=tuple(excluded),
            feasibility=active_feasibility,
            budget=ConstraintUsage(
                limit=cons.max_budget,
                used=round(sum(s.estimated_cost for s in selected), 2),
            ),
            attractions=ConstraintUsage(
                limit=cons.max_attractions, used=len(selected)
            ),
            visit_duration=ConstraintUsage(
                limit=cons.max_visit_duration_minutes,
                used=sum(s.visit_duration_minutes for s in selected),
            ),
            metadata={
                **selection.metadata,
                "route_adjustments": adjustments,
            },
        )

        logger.info(
            "trip_planned",
            feasible=combined_feasible,
            selected=len(selected),
            excluded=len(excluded),
            objective=obj.value,
            route_algorithm=route.algorithm,
        )

        return TripPlanResult(
            feasible=combined_feasible,
            objective=obj,
            selection=final_selection,
            route=route if route.feasible else None,
            travel_time=ConstraintUsage(
                limit=cons.max_total_travel_time_minutes,
                used=round(route.total_travel_time_minutes, 2) if route.feasible else None,
            ),
            distance=ConstraintUsage(
                limit=cons.max_total_distance_km,
                used=round(route.total_distance_km, 2) if route.feasible else None,
            ),
            message=None
            if combined_feasible
            else (
                active_feasibility.violations[0].explanation
                if active_feasibility.violations
                else "Plan is infeasible under current constraints."
            ),
            selection_metadata=dict(final_selection.metadata),
            optimization_metadata={
                "algorithm": route.algorithm,
                "optimal": route.optimal,
                "execution_time_ms": route.execution_time_ms,
                "selection_reason": route.selection_reason or "",
            },
            relaxation_suggestions=active_feasibility.relaxation_suggestions,
        )

    async def _optimize_with_repair(
        self,
        *,
        origin_place: Place,
        dest_place: Place | None,
        selected: list,
        excluded: list[ExcludedPlaceInfo],
        place_by_id: dict[str, Place],
        constraints: TripConstraints,
        objective: TripObjective,
        tour: TourType,
        algorithm: MultiStopAlgorithmName | str,
    ):
        adjustments = 0
        current_selected = list(selected)
        current_excluded = list(excluded)

        while True:
            selected_places = [
                place_by_id[s.place_id]
                for s in current_selected
                if s.place_id in place_by_id
            ]
            stop_ids = [
                s.place_id
                for s in current_selected
                if s.place_id != str(origin_place.id)
                and (dest_place is None or s.place_id != str(dest_place.id))
            ]
            route = await self._route_optimization.optimize_multi_stop(
                origin=str(origin_place.id),
                stops=stop_ids,
                destination=str(dest_place.id) if dest_place else None,
                weight=self._weight_for_objective(objective),
                algorithm=algorithm,
                tour_type=tour,
            )
            feasibility = self._feasibility.evaluate_route(
                route, constraints, selected_places
            )
            if feasibility.feasible:
                return route, current_selected, current_excluded, adjustments

            optional = sorted(
                [
                    s
                    for s in current_selected
                    if s.priority is not PlacePriority.MUST_VISIT
                ],
                key=lambda s: (s.score, s.place_id),
            )
            if not optional:
                return route, current_selected, current_excluded, adjustments

            victim = optional[0]
            current_selected = [
                s for s in current_selected if s.place_id != victim.place_id
            ]
            current_excluded.append(
                ExcludedPlaceInfo(
                    place_id=victim.place_id,
                    place_name=victim.place_name,
                    priority=victim.priority,
                    reason_code=self._reason_from_route_violation(feasibility),
                    reason=self._reason_text_from_route_violation(feasibility),
                    score=victim.score,
                )
            )
            adjustments += 1

    def _discover_demo_candidates(
        self,
        *,
        known_refs: list[str],
        interests: list[str],
    ) -> list[str]:
        """Supply demo catalog candidates for DISCOVERED ranking.

        Does **not** hardcode an itinerary — only expands the candidate pool.
        Interest overlap prefers matching places; when no interests are given,
        higher popularity places are preferred. Size is capped by ranking_top_n
        so TSP thresholds still control optimization size.
        """
        known = {r.strip() for r in known_refs if r and r.strip()}
        known_lower = {k.lower() for k in known}
        interest_list = list(normalize_interests(interests))
        scored: list[tuple[float, float, str, str]] = []
        for place in DEMO_PLACES:
            pid = place.provider_place_id
            if (
                pid in known
                or place.name in known
                or str(place.id) in known
                or place.name.lower() in known_lower
            ):
                continue
            # Skip pure transport hub as a sightseeing discovery target
            if place.metadata.get("role") == "hub":
                continue
            match = interest_match_score(interest_list, place.categories)
            popularity = place.popularity if place.popularity is not None else 0.0
            rating = place.rating if place.rating is not None else 0.0
            scored.append((-match, -(popularity + rating * 0.01), place.name.lower(), pid))

        scored.sort()
        limit = max(1, self._settings.candidate_ranking_top_n)
        return [pid for *_meta, pid in scored[:limit]]

    async def _resolve_many(self, refs: list[str]) -> list[Place]:
        cleaned = [r.strip() for r in refs if r and r.strip()]
        if not cleaned:
            raise ValidationAppError(
                "At least an origin place reference is required.",
                details={"field": "origin"},
            )
        return await self._route_optimization.resolve_places(cleaned, min_places=1)

    async def _matrix_for(self, places: list[Place]) -> RouteMatrix:
        unique: dict[str, Place] = {str(p.id): p for p in places}
        ordered = list(unique.values())
        if len(ordered) < 2:
            return RouteMatrix(legs=(), place_ids=tuple(unique.keys()))
        return await self._route_provider.build_matrix(ordered)

    @staticmethod
    def _index_places(places: list[Place]) -> dict[str, Place]:
        index: dict[str, Place] = {}
        for place in places:
            index[str(place.id)] = place
            index[place.provider_place_id] = place
            index[place.name.strip().lower()] = place
        return index

    @staticmethod
    def _require_ref(ref: str, index: dict[str, Place]) -> Place:
        key = ref.strip()
        place = index.get(key) or index.get(key.lower())
        if place is None:
            raise NotFoundError(
                f"Place reference '{ref}' could not be resolved.",
                details={"ref": ref},
            )
        return place

    @staticmethod
    def _weight_for_objective(objective: TripObjective) -> WeightType:
        if objective is TripObjective.BUDGET_FRIENDLY:
            return WeightType.COST
        return WeightType.TRAVEL_TIME

    @staticmethod
    def _reason_from_route_violation(
        result: FeasibilityResult,
    ) -> ExclusionReasonCode:
        for violation in result.violations:
            if violation.constraint.value == "MAX_TOTAL_TRAVEL_TIME":
                return ExclusionReasonCode.MAX_TOTAL_TRAVEL_TIME
            if violation.constraint.value == "MAX_TOTAL_DISTANCE":
                return ExclusionReasonCode.MAX_TOTAL_DISTANCE
        return ExclusionReasonCode.TRAVEL_OVERHEAD

    @staticmethod
    def _reason_text_from_route_violation(result: FeasibilityResult) -> str:
        if result.violations:
            return (
                "Removed after route optimization because the plan violated: "
                + result.violations[0].explanation
            )
        return "Removed to restore route feasibility."
