"""Equal-weight daily-rebalanced baseline."""

from __future__ import annotations

from typing import Any

import numpy as np

from src.evaluation.backtest import BacktestConfig, BacktestState, run_backtest


def equal_weight_policy(state: BacktestState, drifted_weights: np.ndarray) -> np.ndarray:
    """Rebalance to 1/N each period."""
    n_assets = drifted_weights.shape[0]
    return np.full(n_assets, 1.0 / n_assets, dtype=np.float64)


def run_equal_weight(
    returns_data: np.ndarray,
    *,
    initial_portfolio_value: float = 100_000.0,
    transaction_cost_bps: float = 10.0,
    slippage_bps: float = 0.0,
    risk_free_rate: float = 0.02,
    trading_days_per_year: int = 252,
    confidence_level: float = 0.95,
) -> dict[str, Any]:
    """Run equal-weight daily-rebalanced strategy.

    Each day the portfolio rebalances to w_i = 1/N after returns cause drift.
    Turnover is measured from drifted weights to the equal-weight target.
    """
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
        equal_weight_policy,
        strategy_name="equal_weight",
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
