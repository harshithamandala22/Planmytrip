"""Buy-and-hold baseline — initial allocation, no rebalancing."""

from __future__ import annotations

from typing import Any

import numpy as np

from src.evaluation.backtest import BacktestConfig, BacktestState, run_backtest


def buy_and_hold_policy(state: BacktestState, drifted_weights: np.ndarray) -> np.ndarray:
    """Hold drifted weights — no rebalancing after initialization."""
    return drifted_weights.copy()


def run_buy_and_hold(
    returns_data: np.ndarray,
    *,
    initial_portfolio_value: float = 100_000.0,
    transaction_cost_bps: float = 10.0,
    slippage_bps: float = 0.0,
    risk_free_rate: float = 0.02,
    trading_days_per_year: int = 252,
    confidence_level: float = 0.95,
) -> dict[str, Any]:
    """Run buy-and-hold with equal-weight initial allocation.

    The portfolio starts fully invested at w_i = 1/N. Weights drift naturally
    with asset returns; turnover and transaction costs remain zero thereafter.
    """
    n_assets = returns_data.shape[1]
    initial_weights = np.full(n_assets, 1.0 / n_assets, dtype=np.float64)
    config = BacktestConfig(
        initial_portfolio_value=initial_portfolio_value,
        transaction_cost_bps=transaction_cost_bps,
        slippage_bps=slippage_bps,
        risk_free_rate=risk_free_rate,
        trading_days_per_year=trading_days_per_year,
        confidence_level=confidence_level,
    )
    result = run_backtest(
        returns_data,
        buy_and_hold_policy,
        strategy_name="buy_and_hold",
        initial_weights=initial_weights,
        config=config,
    )
    return {
        "metrics": result.metrics,
        "returns": result.returns,
        "turnovers": result.turnovers,
        "transaction_costs": result.transaction_costs,
        "values": result.values,
        "weights": result.weights,
    }
