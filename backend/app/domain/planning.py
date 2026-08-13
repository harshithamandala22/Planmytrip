"""Trip planning / candidate-selection domain models (Phase 6).

Phase 5 answers: given a set of places, what order is best?
Phase 6 answers: which places should be included?

Selection stays outside TSP — TSP only orders an already-chosen set.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from enum import StrEnum

from app.domain.enums import PlacePriority
from app.domain.multi_stop import MultiStopRoute


class TripObjective(StrEnum):
    BALANCED = "BALANCED"
    MINIMUM_TRAVEL = "MINIMUM_TRAVEL"
    MAXIMUM_EXPERIENCES = "MAXIMUM_EXPERIENCES"
    BUDGET_FRIENDLY = "BUDGET_FRIENDLY"
    RELAXED = "RELAXED"


class ConstraintSeverity(StrEnum):
    HARD = "HARD"
    SOFT = "SOFT"


class ConstraintType(StrEnum):
    MUST_VISIT = "MUST_VISIT"
    MAX_BUDGET = "MAX_BUDGET"
    MAX_ATTRACTIONS = "MAX_ATTRACTIONS"
    MIN_ATTRACTIONS = "MIN_ATTRACTIONS"
    MAX_VISIT_DURATION = "MAX_VISIT_DURATION"
    MAX_TOTAL_TRAVEL_TIME = "MAX_TOTAL_TRAVEL_TIME"
    MAX_TOTAL_DISTANCE = "MAX_TOTAL_DISTANCE"
    OPENING_HOURS = "OPENING_HOURS"
    DAY_BOUNDARY = "DAY_BOUNDARY"
    MAX_DAILY_TRAVEL_TIME = "MAX_DAILY_TRAVEL_TIME"
    MAX_DAILY_DISTANCE = "MAX_DAILY_DISTANCE"
    AVOIDED_HOURS = "AVOIDED_HOURS"
    MAX_ATTRACTIONS_PER_DAY = "MAX_ATTRACTIONS_PER_DAY"
    MIN_ATTRACTIONS_PER_DAY = "MIN_ATTRACTIONS_PER_DAY"


class ExclusionReasonCode(StrEnum):
    MAX_ATTRACTIONS = "MAX_ATTRACTIONS"
    MAX_BUDGET = "MAX_BUDGET"
    MAX_VISIT_DURATION = "MAX_VISIT_DURATION"
    MAX_TOTAL_TRAVEL_TIME = "MAX_TOTAL_TRAVEL_TIME"
    MAX_TOTAL_DISTANCE = "MAX_TOTAL_DISTANCE"
    LOWER_SCORE = "LOWER_SCORE"
    NOT_IN_TOP_CANDIDATES = "NOT_IN_TOP_CANDIDATES"
    TRAVEL_OVERHEAD = "TRAVEL_OVERHEAD"
    RELAXED_OBJECTIVE = "RELAXED_OBJECTIVE"
    DUPLICATE = "DUPLICATE"
    OPENING_HOURS = "OPENING_HOURS"
    CLOSED_ALL_DAYS = "CLOSED_ALL_DAYS"
    NO_DAY_CAPACITY = "NO_DAY_CAPACITY"
    DAY_BOUNDARY = "DAY_BOUNDARY"
    AVOIDED_HOURS = "AVOIDED_HOURS"
    MAX_DAILY_TRAVEL = "MAX_DAILY_TRAVEL"
    MAX_DAILY_DISTANCE = "MAX_DAILY_DISTANCE"


@dataclass(frozen=True, slots=True)
class TripConstraints:
    """Constraints for selection (Phase 6) and scheduling (Phase 7)."""

    max_budget: float | None = None
    max_attractions: int | None = None
    min_attractions: int | None = None
    max_visit_duration_minutes: int | None = None
    max_total_travel_time_minutes: float | None = None
    max_total_distance_km: float | None = None
    max_daily_travel_time_minutes: float | None = None
    max_daily_distance_km: float | None = None
    preferred_hours: tuple[str, ...] = ()
    avoided_hours: tuple[str, ...] = ()
    indoor_outdoor_preference: str | None = None


@dataclass(frozen=True, slots=True)
class ConstraintViolation:
    constraint: ConstraintType
    severity: ConstraintSeverity
    limit: float | int | str | None
    actual: float | int | str | None
    explanation: str
    affected_place_ids: tuple[str, ...] = ()


@dataclass(frozen=True, slots=True)
class FeasibilityResult:
    feasible: bool
    violations: tuple[ConstraintViolation, ...] = ()
    relaxation_suggestions: tuple[str, ...] = ()

    @property
    def hard_violations(self) -> tuple[ConstraintViolation, ...]:
        return tuple(v for v in self.violations if v.severity is ConstraintSeverity.HARD)


@dataclass(frozen=True, slots=True)
class CandidateScoreBreakdown:
    interest: float
    rating: float
    popularity: float
    proximity: float
    priority_bonus: float
    objective_bonus: float
    travel_penalty: float
    total: float


@dataclass(frozen=True, slots=True)
class RankedCandidate:
    place_id: str
    place_name: str
    priority: PlacePriority
    score: float
    breakdown: CandidateScoreBreakdown
    estimated_cost: float
    visit_duration_minutes: int
    approx_travel_overhead_minutes: float


@dataclass(frozen=True, slots=True)
class SelectedPlaceInfo:
    place_id: str
    place_name: str
    priority: PlacePriority
    score: float
    estimated_cost: float
    visit_duration_minutes: int


@dataclass(frozen=True, slots=True)
class ExcludedPlaceInfo:
    place_id: str
    place_name: str
    priority: PlacePriority
    reason_code: ExclusionReasonCode
    reason: str
    score: float | None = None


@dataclass(frozen=True, slots=True)
class ConstraintUsage:
    limit: float | int | None
    used: float | int | None


@dataclass(frozen=True, slots=True)
class SelectionResult:
    feasible: bool
    selected: tuple[SelectedPlaceInfo, ...]
    excluded: tuple[ExcludedPlaceInfo, ...]
    feasibility: FeasibilityResult
    budget: ConstraintUsage
    attractions: ConstraintUsage
    visit_duration: ConstraintUsage
    metadata: dict[str, str | int | float | bool] = field(default_factory=dict)


@dataclass(frozen=True, slots=True)
class TripPlanResult:
    feasible: bool
    objective: TripObjective
    selection: SelectionResult
    route: MultiStopRoute | None
    travel_time: ConstraintUsage
    distance: ConstraintUsage
    message: str | None = None
    selection_metadata: dict[str, str | int | float | bool] = field(default_factory=dict)
    optimization_metadata: dict[str, str | int | float | bool] = field(default_factory=dict)
    relaxation_suggestions: tuple[str, ...] = ()
