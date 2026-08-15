"""Systematic discrete portfolio allocation tables for DQN.

Portfolio weights are continuous, so DQN cannot output arbitrary allocations.
This module builds a finite set of simplex vectors on a coarse grid:

    w_i = k_i * granularity,  k_i in {0, 1, ..., K},  sum_i k_i = 1/granularity

subject to w_i >= 0 and w_i <= max_position_size.

The unconstrained count is stars-and-bars: C(n_units + n_assets - 1, n_units).
For 8 assets and granularity 0.25 (4 units) that is C(11, 4) = 330. Finer
grids explode combinatorially (granularity 0.1 → 19,448). ``max_actions``
caps the table with a deterministic subsample so DQN stays tractable.

Equal-weight 1/N is included as action 0 when it satisfies the position cap.
If 1/N exceeds max_position_size, it is omitted rather than inserted invalidly.
"""

from __future__ import annotations

from typing import Any

import numpy as np

from src.environment.accounting import validate_position_constraint


def count_grid_allocations(n_assets: int, n_units: int, max_units: int) -> int:
    """Count non-negative integer compositions of n_units into n_assets bins."""
    return _count_compositions(n_assets, n_units, max_units)


def _count_compositions(n_bins: int, remaining: int, max_units: int) -> int:
    if n_bins == 1:
        return int(0 <= remaining <= max_units)
    total = 0
    for k in range(min(max_units, remaining) + 1):
        total += _count_compositions(n_bins - 1, remaining - k, max_units)
    return total


def _iter_compositions(n_bins: int, remaining: int, max_units: int):
    if n_bins == 1:
        if 0 <= remaining <= max_units:
            yield (remaining,)
        return
    for k in range(min(max_units, remaining) + 1):
        for tail in _iter_compositions(n_bins - 1, remaining - k, max_units):
            yield (k,) + tail


def generate_discrete_allocations(
    n_assets: int,
    *,
    granularity: float = 0.25,
    max_position_size: float = 1.0,
    max_actions: int | None = None,
    include_equal_weight: bool = True,
) -> np.ndarray:
    """Return an (n_actions, n_assets) table of valid long-only allocations.

    Generation is deterministic: lexicographic unit compositions, equal weight
    first, then an evenly spaced subsample if ``max_actions`` is set.
    """
    if n_assets < 1:
        raise ValueError("n_assets must be >= 1")
    validate_position_constraint(n_assets, max_position_size)
    if granularity <= 0 or granularity > 1:
        raise ValueError("granularity must be in (0, 1]")
    n_units = int(round(1.0 / granularity))
    if not np.isclose(n_units * granularity, 1.0):
        raise ValueError(
            f"granularity {granularity} does not divide 1.0 into an integer number of units"
        )
    max_units = int(np.floor(max_position_size / granularity + 1e-12))
    if max_units < 1:
        raise ValueError("max_position_size is smaller than granularity")
    if max_units * n_assets < n_units:
        raise ValueError("No feasible allocation: max_position_size too tight")

    rows = []
    for units in _iter_compositions(n_assets, n_units, max_units):
        w = np.array(units, dtype=np.float64) * granularity
        if np.any(w < -1e-12) or np.any(w > max_position_size + 1e-12):
            continue
        w = w / w.sum()
        rows.append(w)
    if not rows:
        raise ValueError("Discrete allocation grid is empty")
    table = np.vstack(rows)

    if include_equal_weight:
        equal = np.full(n_assets, 1.0 / n_assets, dtype=np.float64)
        if np.all(equal <= max_position_size + 1e-12):
            if not np.any(np.all(np.isclose(table, equal, atol=1e-8), axis=1)):
                table = np.vstack([equal, table])
            else:
                idx = int(np.where(np.all(np.isclose(table, equal, atol=1e-8), axis=1))[0][0])
                table = np.vstack([table[idx], np.delete(table, idx, axis=0)])

    if np.any(table > max_position_size + 1e-8):
        table = table[np.all(table <= max_position_size + 1e-8, axis=1)]
    if len(table) == 0:
        raise ValueError(
            f"No discrete allocations remain after max_position={max_position_size} filter"
        )

    if max_actions is not None:
        if max_actions < 1:
            raise ValueError("max_actions must be >= 1")
        if len(table) > max_actions:
            keep = np.linspace(0, len(table) - 1, num=max_actions, dtype=int)
            keep[0] = 0
            keep = np.unique(keep)
            table = table[keep]
            if len(table) > max_actions:
                table = table[:max_actions]

    return table.astype(np.float64)


def allocations_from_config(config: dict[str, Any], n_assets: int) -> np.ndarray:
    """Build the DQN action table from config, honoring risk max_position."""
    from src.risk.config import resolve_risk_env_kwargs

    env_kwargs = resolve_risk_env_kwargs(config)
    dqn_cfg = config["dqn"]
    space_cfg = dqn_cfg.get("action_space", {})
    max_actions = space_cfg.get("max_actions", dqn_cfg.get("smoke", {}).get("max_actions"))
    table = generate_discrete_allocations(
        n_assets,
        granularity=float(space_cfg.get("granularity", 0.25)),
        max_position_size=float(env_kwargs["max_position_size"]),
        max_actions=None if max_actions is None else int(max_actions),
        include_equal_weight=bool(space_cfg.get("include_equal_weight", True)),
    )
    if len(table) < 2:
        raise ValueError(
            f"DQN action set too small ({len(table)}) after position constraints. "
            "Relax max_position or granularity."
        )
    return table


def describe_action_space(table: np.ndarray, granularity: float) -> dict[str, Any]:
    """Summary statistics for logging and smoke tests."""
    return {
        "n_actions": int(table.shape[0]),
        "n_assets": int(table.shape[1]),
        "granularity": float(granularity),
        "min_weight": float(table.min()),
        "max_weight": float(table.max()),
        "row_sums_ok": bool(np.allclose(table.sum(axis=1), 1.0)),
    }
