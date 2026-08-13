"""Configuration-driven multi-stop algorithm selection.

When ``algorithm=AUTO``:
- N <= TSP_BITMASK_MAX_N → DP_BITMASK (exact)
- N >  TSP_BITMASK_MAX_N → NEAREST_NEIGHBOR_2OPT (heuristic)
"""

from __future__ import annotations

from dataclasses import dataclass

from app.config import Settings, get_settings
from app.domain.multi_stop import MultiStopAlgorithmName


@dataclass(frozen=True, slots=True)
class AlgorithmSelection:
    algorithm: MultiStopAlgorithmName
    selection_reason: str
    n: int
    threshold: int


def select_multi_stop_algorithm(
    *,
    requested: MultiStopAlgorithmName | str,
    n: int,
    settings: Settings | None = None,
) -> AlgorithmSelection:
    cfg = settings or get_settings()
    threshold = cfg.tsp_bitmask_max_n
    requested_name = MultiStopAlgorithmName(str(requested).upper())

    if requested_name is MultiStopAlgorithmName.DP_BITMASK and n > threshold:
        # Production safeguard: never run exact DP beyond the configured N.
        return AlgorithmSelection(
            algorithm=MultiStopAlgorithmName.NEAREST_NEIGHBOR_2OPT,
            selection_reason=(
                f"Requested DP_BITMASK but N={n} > TSP_BITMASK_MAX_N={threshold}; "
                "using NEAREST_NEIGHBOR_2OPT."
            ),
            n=n,
            threshold=threshold,
        )

    if requested_name is not MultiStopAlgorithmName.AUTO:
        return AlgorithmSelection(
            algorithm=requested_name,
            selection_reason=f"Explicitly requested {requested_name.value}.",
            n=n,
            threshold=threshold,
        )

    if n <= threshold:
        return AlgorithmSelection(
            algorithm=MultiStopAlgorithmName.DP_BITMASK,
            selection_reason=f"N={n} <= TSP_BITMASK_MAX_N={threshold}",
            n=n,
            threshold=threshold,
        )

    return AlgorithmSelection(
        algorithm=MultiStopAlgorithmName.NEAREST_NEIGHBOR_2OPT,
        selection_reason=f"N={n} > TSP_BITMASK_MAX_N={threshold}",
        n=n,
        threshold=threshold,
    )


def should_run_exact_dp(n: int, settings: Settings | None = None) -> bool:
    cfg = settings or get_settings()
    return n <= cfg.tsp_bitmask_max_n
