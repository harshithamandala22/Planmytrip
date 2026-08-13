"""Shared types for the weighted graph engine.

These are plain algorithm-layer types -- no provider, ORM, or HTTP imports.
The graph engine identifies places by stable string node ids (typically the
string form of a domain `Place.id` UUID) and never depends on how those
places were discovered.
"""

from __future__ import annotations

from enum import StrEnum

# Re-export domain TravelMode so algorithm callers can import from one place.
from app.domain.enums import TravelMode as TravelMode


class WeightType(StrEnum):
    """Which numeric attribute of an edge Dijkstra (and later A*) optimizes.

    Kept as an enum so algorithm code never scatters string comparisons or
    magic field names when extracting edge costs.
    """

    DISTANCE = "DISTANCE"
    TRAVEL_TIME = "TRAVEL_TIME"
    COST = "COST"


class GraphDirection(StrEnum):
    """Whether the graph stores one-way or two-way edges by default."""

    DIRECTED = "DIRECTED"
    UNDIRECTED = "UNDIRECTED"
