"""Lightweight graph node representing a travel location."""

from __future__ import annotations

from dataclasses import dataclass


@dataclass(frozen=True, slots=True)
class GraphNode:
    """A node in the travel graph.

    Intentionally thin: enough identity and coordinates for routing /
    heuristics, without embedding a full `Place` object. `place_id` is the
    stable domain identifier (UUID string); `id` is the graph's own node key
    (usually identical to `place_id`).
    """

    id: str
    place_id: str
    name: str
    latitude: float
    longitude: float
