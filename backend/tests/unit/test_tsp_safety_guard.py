"""Phase 13: exact TSP cannot run beyond configured threshold."""

from __future__ import annotations

from app.config import Settings
from app.domain.multi_stop import MultiStopAlgorithmName
from app.optimization.strategy.selection import (
    select_multi_stop_algorithm,
    should_run_exact_dp,
)


def test_auto_uses_heuristic_above_threshold() -> None:
    settings = Settings(_env_file=None, tsp_bitmask_max_n=12)
    sel = select_multi_stop_algorithm(
        requested=MultiStopAlgorithmName.AUTO, n=13, settings=settings
    )
    assert sel.algorithm is MultiStopAlgorithmName.NEAREST_NEIGHBOR_2OPT
    assert "N=13" in sel.selection_reason
    assert should_run_exact_dp(13, settings) is False


def test_explicit_dp_is_downgraded_above_threshold() -> None:
    settings = Settings(_env_file=None, tsp_bitmask_max_n=12)
    sel = select_multi_stop_algorithm(
        requested=MultiStopAlgorithmName.DP_BITMASK, n=15, settings=settings
    )
    assert sel.algorithm is MultiStopAlgorithmName.NEAREST_NEIGHBOR_2OPT
    assert "DP_BITMASK" in sel.selection_reason
    assert "NEAREST_NEIGHBOR_2OPT" in sel.selection_reason


def test_explicit_dp_allowed_at_threshold() -> None:
    settings = Settings(_env_file=None, tsp_bitmask_max_n=12)
    sel = select_multi_stop_algorithm(
        requested=MultiStopAlgorithmName.DP_BITMASK, n=12, settings=settings
    )
    assert sel.algorithm is MultiStopAlgorithmName.DP_BITMASK
