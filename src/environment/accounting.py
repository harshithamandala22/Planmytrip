"""Portfolio accounting utilities shared by environment and baselines."""

from __future__ import annotations

import numpy as np


def validate_position_constraint(n_assets: int, max_position_size: float) -> None:
    """Raise if a long-only fully invested portfolio cannot satisfy the cap."""
    if max_position_size <= 0:
        raise ValueError("max_position_size must be positive")
    if max_position_size * n_assets < 1.0 - 1e-12:
        raise ValueError(
            f"Infeasible position constraint: {n_assets} assets with "
            f"max_position={max_position_size} cannot sum to 1 "
            f"(need max_position >= {1.0 / n_assets:.6f})"
        )
    if 1.0 / n_assets > max_position_size + 1e-12:
        raise ValueError(
            f"Equal-weight 1/{n_assets}={1.0 / n_assets:.6f} exceeds "
            f"max_position={max_position_size}"
        )


def normalize_weights(
    weights: np.ndarray,
    max_position_size: float = 1.0,
) -> np.ndarray:
    """Project weights onto {w: sum w = 1, 0 <= w_i <= max_position_size}.

    Raises ValueError if the cap makes a fully invested long-only book impossible.
    """
    w = np.asarray(weights, dtype=np.float64).ravel()
    n = len(w)
    validate_position_constraint(n, max_position_size)

    w = np.maximum(w, 0.0)
    if w.sum() <= 0:
        return np.full(n, 1.0 / n, dtype=np.float64)

    remaining_mass = 1.0
    result = np.zeros(n, dtype=np.float64)
    active = np.ones(n, dtype=bool)

    for _ in range(n + 1):
        idx = np.flatnonzero(active)
        if len(idx) == 0:
            break
        sub = w[idx]
        s = float(sub.sum())
        if s <= 0:
            share = remaining_mass / len(idx)
            if share > max_position_size + 1e-10:
                raise ValueError(
                    "Infeasible position constraint while redistributing residual mass"
                )
            result[idx] = share
            break
        scaled = sub / s * remaining_mass
        over = scaled > max_position_size + 1e-10
        if not np.any(over):
            result[idx] = scaled
            break
        viol = idx[over]
        result[viol] = max_position_size
        remaining_mass -= max_position_size * len(viol)
        active[viol] = False
        w[viol] = 0.0
        if remaining_mass < -1e-10:
            raise ValueError("Infeasible position constraint: residual mass is negative")

    total = result.sum()
    if total <= 0:
        raise ValueError("Weight projection produced a zero vector")
    result = result / total
    if np.any(result > max_position_size + 1e-8):
        raise ValueError(
            f"Weight projection violated max_position={max_position_size}: {result}"
        )
    return result


def compute_turnover(
    new_weights: np.ndarray,
    previous_weights: np.ndarray,
) -> float:
    """Turnover as sum of absolute weight changes (one-way)."""
    return float(np.sum(np.abs(new_weights - previous_weights)))


def compute_transaction_cost(turnover: float, cost_bps: float) -> float:
    """Transaction cost as a fraction of portfolio value.

    cost_bps: cost in basis points (1 bp = 0.0001)
    cost = turnover × (bps / 10_000)
    """
    return turnover * (cost_bps / 10_000.0)


def compute_slippage(turnover: float, slippage_rate: float) -> float:
    """Proportional slippage as a fraction of portfolio value.

    slippage_rate is a decimal (e.g. 0.0005 = 5 bps), not mixed into txn cost.
    slippage_cost = turnover × slippage_rate
    """
    return turnover * slippage_rate


def compute_portfolio_return(
    weights: np.ndarray,
    asset_returns: np.ndarray,
) -> float:
    """Portfolio return = weighted sum of asset returns."""
    return float(np.dot(weights, asset_returns))


def update_portfolio_value(
    portfolio_value: float,
    portfolio_return: float,
    transaction_cost: float,
    slippage_cost: float = 0.0,
) -> float:
    """Update portfolio value after returns and *economic* trading costs."""
    gross = portfolio_value * (1.0 + portfolio_return)
    return gross * (1.0 - transaction_cost - slippage_cost)
