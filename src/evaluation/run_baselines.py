"""Run all classical baselines on a return path and return BacktestResults."""

from __future__ import annotations

from typing import Any

import numpy as np

from src.baselines.buy_and_hold import buy_and_hold_policy
from src.baselines.equal_weight import equal_weight_policy
from src.baselines.markowitz_strategy import MarkowitzPolicy
from src.evaluation.backtest import BacktestConfig, BacktestResult, run_backtest


def run_all_baselines(
    returns_data: np.ndarray,
    config: BacktestConfig,
    *,
    markowitz_kwargs: dict[str, Any] | None = None,
) -> list[BacktestResult]:
    """Run Equal Weight, Buy & Hold, and Markowitz on the same return path."""
    markowitz_kwargs = markowitz_kwargs or {}
    policy = MarkowitzPolicy(
        estimation_window=markowitz_kwargs.get("estimation_window", 252),
        rebalance_frequency=markowitz_kwargs.get("rebalance_frequency", 21),
        risk_aversion=markowitz_kwargs.get("risk_aversion", 2.0),
        max_position_size=markowitz_kwargs.get("max_position_size", 1.0),
        trading_days_per_year=config.trading_days_per_year,
    )

    results = [
        run_backtest(
            returns_data,
            equal_weight_policy,
            strategy_name="equal_weight",
            config=config,
        ),
        run_backtest(
            returns_data,
            buy_and_hold_policy,
            strategy_name="buy_and_hold",
            config=config,
        ),
        run_backtest(
            returns_data,
            policy,
            strategy_name="markowitz",
            config=config,
        ),
    ]
    return results


def dict_result_to_backtest(name: str, d: dict[str, Any]) -> BacktestResult:
    """Convert legacy dict output to BacktestResult."""
    return BacktestResult(
        strategy_name=name,
        returns=d["returns"],
        values=d["values"],
        weights=d["weights"],
        turnovers=d["turnovers"],
        transaction_costs=d.get("transaction_costs", np.zeros_like(d["returns"])),
        slippage_costs=np.zeros_like(d["returns"]),
        metrics=d["metrics"],
    )
