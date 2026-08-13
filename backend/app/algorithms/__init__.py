"""Algorithms layer: independently testable DSA implementations.

Graph representation, Dijkstra, A*, DP+Bitmask TSP, Nearest Neighbor, 2-opt,
and candidate-selection algorithms live here. Every algorithm in this
package:

- operates only on plain dataclasses (nodes, edges, weights);
- has zero imports from ``app.providers``, ``httpx``, or any LLM SDK;
- returns structured results suitable for the Algorithm Insights page.

The LLM must never substitute for these algorithms.
"""

from app.algorithms.graph import (
    GraphDirection,
    GraphEdge,
    GraphNode,
    PriorityQueue,
    TravelMode,
    WeightedGraph,
    WeightType,
)
from app.algorithms.shortest_path import ShortestPathResult, dijkstra, reconstruct_path

__all__ = [
    "GraphDirection",
    "GraphEdge",
    "GraphNode",
    "PriorityQueue",
    "ShortestPathResult",
    "TravelMode",
    "WeightType",
    "WeightedGraph",
    "dijkstra",
    "reconstruct_path",
]
