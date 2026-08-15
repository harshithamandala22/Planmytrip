"""Unified portfolio backtesting engine.

All strategies (baselines and future RL agents) flow through this module:

    Strategy -> target weights -> portfolio accounting -> metrics

Accounting convention (matches PortfolioEnv):
    1. Earn return on weights held during the period.
    2. Compute post-return drifted weights.
    3. Rebalance to target weights, paying turnover-based costs.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any, Callable, Protocol

import numpy as np

from src.environment.accounting import (
    compute_portfolio_return,
    compute_slippage,
    compute_transaction_cost,
    compute_turnover,
    update_portfolio_value,
)
from src.evaluation.metrics import compute_all_metrics


def drift_weights(weights: np.ndarray, asset_returns: np.ndarray) -> np.ndarray:
    """Post-return portfolio weights before rebalancing."""
    gross = 1.0 + asset_returns
    drifted = weights * gross
    total = drifted.sum()
    if total <= 0:
        return weights.copy()
    return drifted / total


@dataclass
class BacktestConfig:
    """Shared backtest settings."""

    initial_portfolio_value: float = 100_000.0
    transaction_cost_bps: float = 10.0
    slippage_bps: float = 0.0
    risk_free_rate: float = 0.02
    trading_days_per_year: int = 252
    confidence_level: float = 0.95


@dataclass
class BacktestState:
    """Mutable state passed to strategy callbacks."""

    step: int
    weights: np.ndarray
    portfolio_value: float
    returns_data: np.ndarray
    weight_history: list[np.ndarray] = field(default_factory=list)
    value_history: list[float] = field(default_factory=list)


class WeightPolicy(Protocol):
    """Protocol for strategies that produce rebalance targets."""

    def __call__(self, state: BacktestState, drifted_weights: np.ndarray) -> np.ndarray:
        """Return target weights after observing drifted post-return weights."""
        ...


@dataclass
class BacktestResult:
    """Standardized backtest output."""

    strategy_name: str
    returns: np.ndarray
    values: np.ndarray
    weights: list[np.ndarray]
    turnovers: np.ndarray
    transaction_costs: np.ndarray
    slippage_costs: np.ndarray
    metrics: dict[str, float]

    def to_row(self) -> dict[str, Any]:
        """Flat dict for comparison tables."""
        row = {"strategy": self.strategy_name, **self.metrics}
        row["final_value"] = float(self.values[-1])
        row["total_transaction_costs"] = float(np.sum(self.transaction_costs))
        row["total_slippage_costs"] = float(np.sum(self.slippage_costs))
        return row


def backtest_config_from_app_config(config: dict[str, Any]) -> BacktestConfig:
    """Build BacktestConfig using resolved economic costs (not RL penalties)."""
    from src.risk.config import resolve_risk_env_kwargs

    env_kwargs = resolve_risk_env_kwargs(config)
    eval_cfg = config["evaluation"]
    return BacktestConfig(
        initial_portfolio_value=env_kwargs["initial_portfolio_value"],
        transaction_cost_bps=env_kwargs["transaction_cost_bps"],
        slippage_bps=env_kwargs["slippage_bps"],
        risk_free_rate=eval_cfg["risk_free_rate"],
        trading_days_per_year=eval_cfg["trading_days_per_year"],
        confidence_level=eval_cfg.get("confidence_level", 0.95),
    )


def run_backtest(
    returns_data: np.ndarray,
    weight_policy: WeightPolicy | Callable[[BacktestState, np.ndarray], np.ndarray],
    *,
    strategy_name: str = "strategy",
    initial_weights: np.ndarray | None = None,
    config: BacktestConfig | None = None,
) -> BacktestResult:
    """Run a backtest with a unified accounting loop."""
    if returns_data.ndim != 2:
        raise ValueError("returns_data must have shape (T, n_assets)")

    cfg = config or BacktestConfig()
    n_steps, n_assets = returns_data.shape
    weights = (
        initial_weights.copy()
        if initial_weights is not None
        else np.full(n_assets, 1.0 / n_assets, dtype=np.float64)
    )

    state = BacktestState(
        step=0,
        weights=weights,
        portfolio_value=cfg.initial_portfolio_value,
        returns_data=returns_data,
        value_history=[cfg.initial_portfolio_value],
    )

    port_returns: list[float] = []
    turnovers: list[float] = []
    txn_costs: list[float] = []
    slippage_costs: list[float] = []
    weight_history: list[np.ndarray] = [weights.copy()]

    for t in range(n_steps):
        asset_returns = returns_data[t]
        port_return = compute_portfolio_return(weights, asset_returns)
        drifted = drift_weights(weights, asset_returns)

        state.step = t
        target = weight_policy(state, drifted)

        turnover = compute_turnover(target, drifted)
        txn_cost = compute_transaction_cost(turnover, cfg.transaction_cost_bps)
        slippage = compute_slippage(turnover, cfg.slippage_bps / 10_000.0)

        # Economic costs only — RL shaping penalties never hit wealth.

        state.portfolio_value = update_portfolio_value(
            state.portfolio_value, port_return, txn_cost, slippage
        )

        net_return = port_return - txn_cost - slippage
        port_returns.append(net_return)
        turnovers.append(turnover)
        txn_costs.append(txn_cost)
        slippage_costs.append(slippage)
        weight_history.append(target.copy())
        state.weight_history = weight_history
        state.value_history.append(state.portfolio_value)
        weights = target
        state.weights = weights

    returns_arr = np.array(port_returns, dtype=np.float64)
    turnovers_arr = np.array(turnovers, dtype=np.float64)
    txn_arr = np.array(txn_costs, dtype=np.float64)

    metrics = compute_all_metrics(
        returns_arr,
        turnovers_arr,
        risk_free_rate=cfg.risk_free_rate,
        trading_days_per_year=cfg.trading_days_per_year,
        confidence_level=cfg.confidence_level,
        transaction_costs=txn_arr,
        final_value=state.portfolio_value,
    )

    return BacktestResult(
        strategy_name=strategy_name,
        returns=returns_arr,
        values=np.array(state.value_history, dtype=np.float64),
        weights=weight_history,
        turnovers=turnovers_arr,
        transaction_costs=txn_arr,
        slippage_costs=np.array(slippage_costs, dtype=np.float64),
        metrics=metrics,
    )


def compare_strategies(results: list[BacktestResult]) -> list[dict[str, Any]]:
    """Build comparison rows for a set of strategy results."""
    return [r.to_row() for r in results]


def print_comparison_table(results: list[BacktestResult]) -> None:
    """Print a formatted strategy comparison table."""
    columns = [
        "strategy",
        "cagr",
        "volatility",
        "sharpe",
        "sortino",
        "max_drawdown",
        "avg_turnover",
        "final_value",
    ]
    rows = compare_strategies(results)
    widths = {col: max(len(col), *(len(f"{row.get(col, 0):.4f}") if isinstance(row.get(col), float) else len(str(row.get(col, ""))) for row in rows)) for col in columns}

    header = " | ".join(col.ljust(widths[col]) for col in columns)
    print(header)
    print("-|-".join("-" * widths[col] for col in columns))
    for row in rows:
        cells = []
        for col in columns:
            val = row.get(col, "")
            if isinstance(val, float):
                cells.append(f"{val:.4f}".ljust(widths[col]))
            else:
                cells.append(str(val).ljust(widths[col]))
        print(" | ".join(cells))
