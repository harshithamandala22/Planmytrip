"""Weighted travel edge between two graph nodes."""

from __future__ import annotations

from dataclasses import dataclass

from app.algorithms.graph.types import TravelMode, WeightType
from app.core.exceptions import ValidationAppError


@dataclass(frozen=True, slots=True)
class GraphEdge:
    """A directed travel connection with multi-dimensional weights.

    Even in an undirected graph, edges are stored as directed pairs
    (A→B and B→A) so asymmetric real-world travel times can be modeled
    later without changing the edge representation.
    """

    source_id: str
    destination_id: str
    distance_km: float
    travel_time_minutes: float
    cost: float = 0.0
    travel_mode: TravelMode = TravelMode.DRIVING

    def __post_init__(self) -> None:
        if self.distance_km < 0:
            raise ValidationAppError(
                "Edge distance_km must be non-negative. "
                "Dijkstra cannot handle negative edge weights.",
                details={
                    "source_id": self.source_id,
                    "destination_id": self.destination_id,
                    "distance_km": self.distance_km,
                },
            )
        if self.travel_time_minutes < 0:
            raise ValidationAppError(
                "Edge travel_time_minutes must be non-negative. "
                "Dijkstra cannot handle negative edge weights.",
                details={
                    "source_id": self.source_id,
                    "destination_id": self.destination_id,
                    "travel_time_minutes": self.travel_time_minutes,
                },
            )
        if self.cost < 0:
            raise ValidationAppError(
                "Edge cost must be non-negative. "
                "Dijkstra cannot handle negative edge weights.",
                details={
                    "source_id": self.source_id,
                    "destination_id": self.destination_id,
                    "cost": self.cost,
                },
            )

    def weight(self, weight_type: WeightType) -> float:
        """Extract the numeric cost for the requested optimization objective."""
        if weight_type is WeightType.DISTANCE:
            return self.distance_km
        if weight_type is WeightType.TRAVEL_TIME:
            return self.travel_time_minutes
        if weight_type is WeightType.COST:
            return self.cost
        raise ValidationAppError(
            f"Unsupported weight type: {weight_type}",
            details={"weight_type": str(weight_type)},
        )
