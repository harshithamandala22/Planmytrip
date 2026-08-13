"""Configuration-driven algorithm selection (DP vs heuristic by N)."""

from app.optimization.strategy.selection import (
    AlgorithmSelection,
    select_multi_stop_algorithm,
    should_run_exact_dp,
)

__all__ = [
    "AlgorithmSelection",
    "select_multi_stop_algorithm",
    "should_run_exact_dp",
]
