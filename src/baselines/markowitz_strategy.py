"""Markowitz mean-variance baseline with rolling estimation."""

from __future__ import annotations

from typing import Any

import numpy as np

from src.baselines.markowitz import estimate_mu_cov, markowitz_weights
from src.evaluation.backtest import BacktestConfig, BacktestState, run_backtest


class MarkowitzPolicy:
    """Rolling Markowitz rebalance policy using only past returns."""

    def __init__(
        self,
        *,
        estimation_window: int = 252,
        rebalance_frequency: int = 21,
        risk_aversion: float = 2.0,
        max_position_size: float = 1.0,
        trading_days_per_year: int = 252,
    ) -> None:
        self.estimation_window = estimation_window
        self.rebalance_frequency = rebalance_frequency
        self.risk_aversion = risk_aversion
        self.max_position_size = max_position_size
        self.trading_days_per_year = trading_days_per_year
        self._last_target: np.ndarray | None = None

    def __call__(self, state: BacktestState, drifted_weights: np.ndarray) -> np.ndarray:
        n_assets = drifted_weights.shape[0]
        equal_weight = np.full(n_assets, 1.0 / n_assets, dtype=np.float64)

        if state.step < self.estimation_window:
            self._last_target = equal_weight.copy()
            return equal_weight

        if state.step % self.rebalance_frequency != 0:
            return drifted_weights.copy()

        start = state.step - self.estimation_window
        history = state.returns_data[start:state.step]
        mu, cov = estimate_mu_cov(
            history,
            annualize=True,
            trading_days_per_year=self.trading_days_per_year,
        )
        target = markowitz_weights(
            mu,
            cov,
            risk_aversion=self.risk_aversion,
            max_position_size=self.max_position_size,
        )
        self._last_target = target.copy()
        return target


def run_markowitz(
    returns_data: np.ndarray,
    *,
    initial_portfolio_value: float = 100_000.0,
    transaction_cost_bps: float = 10.0,
    slippage_bps: float = 0.0,
    risk_free_rate: float = 0.02,
    trading_days_per_year: int = 252,
    confidence_level: float = 0.95,
    estimation_window: int = 252,
    rebalance_frequency: int = 21,
    risk_aversion: float = 2.0,
    max_position_size: float = 1.0,
) -> dict[str, Any]:
    """Run rolling Markowitz mean-variance strategy.

    Mu and Sigma are re-estimated from the trailing ``estimation_window`` of
    **past** returns only (rows ``[t-window, t)`` at step ``t``).
    """
    policy = MarkowitzPolicy(
        estimation_window=estimation_window,
        rebalance_frequency=rebalance_frequency,
        risk_aversion=risk_aversion,
        max_position_size=max_position_size,
        trading_days_per_year=trading_days_per_year,
    )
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
        policy,
        strategy_name="markowitz",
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
