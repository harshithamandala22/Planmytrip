"""Candidate ranking and attraction selection (Phase 6).

Import concrete modules directly when needed to avoid circular imports with
``app.optimization.feasibility``.
"""

from app.algorithms.selection.interest import interest_match_score, normalize_interests
from app.algorithms.selection.knapsack import greedy_select, knapsack_select

__all__ = [
    "greedy_select",
    "interest_match_score",
    "knapsack_select",
    "normalize_interests",
]
