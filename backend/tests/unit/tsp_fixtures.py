"""Shared helpers for multi-stop / TSP unit tests."""

from __future__ import annotations

from app.algorithms.graph.types import WeightType
from app.algorithms.tsp.problem import MultiStopProblem, normalize_multi_stop_problem
from app.domain.enums import TravelMode
from app.domain.multi_stop import TourType
from app.domain.route import RouteLeg, RouteMatrix


def matrix_from_weights(
    place_ids: list[str],
    weights: dict[tuple[str, str], tuple[float, float, float]],
) -> RouteMatrix:
    """Build a RouteMatrix from (origin, dest) → (distance, time, cost)."""
    legs: list[RouteLeg] = []
    for (origin, dest), (distance, time, cost) in weights.items():
        legs.append(
            RouteLeg(
                origin_place_id=origin,
                destination_place_id=dest,
                distance_km=distance,
                travel_time_minutes=time,
                cost=cost,
                travel_mode=TravelMode.DRIVING,
            )
        )
    return RouteMatrix(legs=tuple(legs), place_ids=tuple(place_ids))


def known_asymmetric_matrix() -> RouteMatrix:
    """Small asymmetric graph with a known open optimal tour.

    Places: S, A, B, T

    Open TSP: start S, visit {A,B}, end T
    Optimal under DISTANCE: S → A → B → T  cost 1+2+3 = 6
    Alternative: S → B → A → T  cost 10+4+5 = 19
    """
    return matrix_from_weights(
        ["S", "A", "B", "T"],
        {
            ("S", "A"): (1.0, 1.0, 1.0),
            ("S", "B"): (10.0, 10.0, 10.0),
            ("A", "B"): (2.0, 2.0, 2.0),
            ("B", "A"): (4.0, 4.0, 4.0),
            ("A", "T"): (5.0, 5.0, 5.0),
            ("B", "T"): (3.0, 3.0, 3.0),
            # Asymmetry: reverse edges differ
            ("A", "S"): (9.0, 9.0, 9.0),
            ("B", "S"): (8.0, 8.0, 8.0),
            ("T", "A"): (7.0, 7.0, 7.0),
            ("T", "B"): (6.0, 6.0, 6.0),
            ("T", "S"): (100.0, 100.0, 100.0),
            ("S", "T"): (50.0, 50.0, 50.0),
        },
    )


def open_problem(
    *,
    stops: list[str] | None = None,
    weight: WeightType = WeightType.DISTANCE,
) -> MultiStopProblem:
    return normalize_multi_stop_problem(
        origin_id="S",
        stop_ids=stops if stops is not None else ["A", "B"],
        destination_id="T",
        tour_type=TourType.OPEN,
        weight_type=weight,
    )


def closed_problem(
    *,
    stops: list[str] | None = None,
    weight: WeightType = WeightType.DISTANCE,
) -> MultiStopProblem:
    return normalize_multi_stop_problem(
        origin_id="S",
        stop_ids=stops if stops is not None else ["A", "B"],
        destination_id=None,
        tour_type=TourType.CLOSED,
        weight_type=weight,
    )


def poor_open_route_matrix() -> RouteMatrix:
    """Matrix where NN picks a bad first hop that 2-opt can improve.

    Open: S → visit {A,B,C} → T
    Distances crafted so NN: S→A→B→C→T (cost high)
    Better: S→C→B→A→T
    """
    return matrix_from_weights(
        ["S", "A", "B", "C", "T"],
        {
            ("S", "A"): (1.0, 1.0, 1.0),
            ("S", "B"): (5.0, 5.0, 5.0),
            ("S", "C"): (4.0, 4.0, 4.0),
            ("A", "B"): (1.0, 1.0, 1.0),
            ("A", "C"): (10.0, 10.0, 10.0),
            ("A", "T"): (20.0, 20.0, 20.0),
            ("B", "A"): (1.0, 1.0, 1.0),
            ("B", "C"): (1.0, 1.0, 1.0),
            ("B", "T"): (10.0, 10.0, 10.0),
            ("C", "A"): (1.0, 1.0, 1.0),
            ("C", "B"): (1.0, 1.0, 1.0),
            ("C", "T"): (1.0, 1.0, 1.0),
            # fill reverse / extras for completeness
            ("T", "A"): (1.0, 1.0, 1.0),
            ("T", "B"): (1.0, 1.0, 1.0),
            ("T", "C"): (1.0, 1.0, 1.0),
            ("T", "S"): (1.0, 1.0, 1.0),
        },
    )
