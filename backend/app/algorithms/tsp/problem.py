"""TSP / multi-stop problem definition (open and closed tours)."""

from __future__ import annotations

from dataclasses import dataclass

from app.algorithms.graph.types import WeightType
from app.core.exceptions import ValidationAppError
from app.domain.multi_stop import TourType


@dataclass(frozen=True, slots=True)
class MultiStopProblem:
    """Normalized multi-stop ordering problem.

    ``stop_ids`` are the required intermediate locations to order.
    Origin (and open-tour destination) are fixed endpoints and are not
    permuted.
    """

    origin_id: str
    stop_ids: tuple[str, ...]
    destination_id: str | None
    tour_type: TourType
    weight_type: WeightType

    @property
    def n(self) -> int:
        """Number of intermediate stops to order (drives exact vs heuristic)."""
        return len(self.stop_ids)

    def end_id(self) -> str:
        """Node that closes the tour after the last intermediate stop."""
        if self.tour_type is TourType.CLOSED:
            return self.origin_id
        if self.destination_id is None:
            raise ValidationAppError(
                "Open TSP without a destination has no fixed end node.",
                details={"tour_type": self.tour_type.value},
            )
        return self.destination_id


def normalize_multi_stop_problem(
    *,
    origin_id: str,
    stop_ids: list[str],
    destination_id: str | None,
    tour_type: TourType,
    weight_type: WeightType,
) -> MultiStopProblem:
    """Deduplicate stops and remove endpoints that were accidentally included."""
    if not origin_id:
        raise ValidationAppError(
            "Origin is required for multi-stop optimization.",
            details={"field": "origin"},
        )

    if tour_type is TourType.OPEN and not destination_id:
        # Open tour may end at the last stop when destination is omitted.
        destination_id = None
    if tour_type is TourType.CLOSED:
        destination_id = origin_id

    seen: set[str] = set()
    cleaned: list[str] = []
    for stop in stop_ids:
        sid = stop.strip()
        if not sid:
            continue
        if sid == origin_id:
            continue
        if tour_type is TourType.OPEN and destination_id and sid == destination_id:
            continue
        if sid in seen:
            continue
        seen.add(sid)
        cleaned.append(sid)

    if tour_type is TourType.OPEN and destination_id and destination_id == origin_id:
        # Degenerate open trip with same start/end — treat as closed.
        tour_type = TourType.CLOSED

    return MultiStopProblem(
        origin_id=origin_id,
        stop_ids=tuple(cleaned),
        destination_id=destination_id if tour_type is TourType.OPEN else origin_id,
        tour_type=tour_type,
        weight_type=weight_type,
    )
