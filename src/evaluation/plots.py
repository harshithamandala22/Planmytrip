"""Reusable plotting utilities for strategy evaluation."""

from __future__ import annotations

from pathlib import Path
from typing import Sequence

import matplotlib.pyplot as plt
import numpy as np

from src.evaluation.backtest import BacktestResult
from src.evaluation.metrics import sharpe_ratio


def _wealth_curve(returns: np.ndarray, initial_value: float) -> np.ndarray:
    return initial_value * np.cumprod(1.0 + returns)


def plot_cumulative_wealth(
    results: Sequence[BacktestResult],
    *,
    title: str = "Cumulative Wealth",
    save_path: Path | str | None = None,
) -> plt.Figure:
    """Plot cumulative portfolio value for multiple strategies."""
    fig, ax = plt.subplots(figsize=(10, 5))
    for result in results:
        initial = result.values[0]
        wealth = result.values[1:] if len(result.values) == len(result.returns) + 1 else _wealth_curve(result.returns, initial)
        ax.plot(wealth, label=result.strategy_name, linewidth=1.5)
    ax.set_title(title)
    ax.set_xlabel("Trading day")
    ax.set_ylabel("Portfolio value")
    ax.legend()
    ax.grid(True, alpha=0.3)
    fig.tight_layout()
    if save_path:
        fig.savefig(save_path, dpi=120)
    return fig


def plot_drawdown_curves(
    results: Sequence[BacktestResult],
    *,
    title: str = "Drawdown",
    save_path: Path | str | None = None,
) -> plt.Figure:
    """Plot drawdown over time for multiple strategies."""
    fig, ax = plt.subplots(figsize=(10, 4))
    for result in results:
        wealth = np.cumprod(1.0 + result.returns)
        peak = np.maximum.accumulate(wealth)
        dd = (peak - wealth) / peak
        ax.plot(dd, label=result.strategy_name, linewidth=1.2)
    ax.set_title(title)
    ax.set_xlabel("Trading day")
    ax.set_ylabel("Drawdown")
    ax.legend()
    ax.grid(True, alpha=0.3)
    fig.tight_layout()
    if save_path:
        fig.savefig(save_path, dpi=120)
    return fig


def plot_weights_over_time(
    result: BacktestResult,
    asset_labels: Sequence[str] | None = None,
    *,
    title: str | None = None,
    save_path: Path | str | None = None,
) -> plt.Figure:
    """Plot portfolio weight evolution for a single strategy."""
    weights = np.array(result.weights)
    n_assets = weights.shape[1]
    labels = asset_labels or [f"Asset {i}" for i in range(n_assets)]
    fig, ax = plt.subplots(figsize=(10, 5))
    for i in range(n_assets):
        ax.plot(weights[:, i], label=labels[i], linewidth=1.0)
    ax.set_title(title or f"Portfolio Weights — {result.strategy_name}")
    ax.set_xlabel("Trading day")
    ax.set_ylabel("Weight")
    ax.legend(loc="upper left", fontsize=8, ncol=2)
    ax.grid(True, alpha=0.3)
    fig.tight_layout()
    if save_path:
        fig.savefig(save_path, dpi=120)
    return fig


def plot_rolling_sharpe(
    result: BacktestResult,
    *,
    window: int = 63,
    risk_free_rate: float = 0.02,
    trading_days_per_year: int = 252,
    title: str | None = None,
    save_path: Path | str | None = None,
) -> plt.Figure:
    """Plot rolling Sharpe ratio for a single strategy."""
    returns = result.returns
    rolling = np.full(len(returns), np.nan)
    for t in range(window, len(returns) + 1):
        rolling[t - 1] = sharpe_ratio(
            returns[t - window : t],
            risk_free_rate,
            trading_days_per_year,
        )
    fig, ax = plt.subplots(figsize=(10, 4))
    ax.plot(rolling, linewidth=1.2)
    ax.set_title(title or f"Rolling Sharpe ({window}d) — {result.strategy_name}")
    ax.set_xlabel("Trading day")
    ax.set_ylabel("Sharpe ratio")
    ax.grid(True, alpha=0.3)
    fig.tight_layout()
    if save_path:
        fig.savefig(save_path, dpi=120)
    return fig


def plot_strategy_comparison_bars(
    results: Sequence[BacktestResult],
    metric: str = "sharpe",
    *,
    title: str | None = None,
    save_path: Path | str | None = None,
) -> plt.Figure:
    """Bar chart comparing a single metric across strategies."""
    names = [r.strategy_name for r in results]
    values = [r.metrics.get(metric, 0.0) for r in results]
    fig, ax = plt.subplots(figsize=(8, 4))
    ax.bar(names, values)
    ax.set_title(title or f"Strategy Comparison — {metric}")
    ax.set_ylabel(metric)
    ax.grid(True, axis="y", alpha=0.3)
    fig.tight_layout()
    if save_path:
        fig.savefig(save_path, dpi=120)
    return fig


def save_all_baseline_plots(
    results: Sequence[BacktestResult],
    output_dir: Path | str,
    asset_labels: Sequence[str] | None = None,
    risk_free_rate: float = 0.02,
    trading_days_per_year: int = 252,
) -> None:
    """Save standard evaluation plots for a set of backtest results."""
    output_dir = Path(output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)

    plot_cumulative_wealth(
        results,
        save_path=output_dir / "cumulative_wealth.png",
    )
    plt.close()
    plot_drawdown_curves(
        results,
        save_path=output_dir / "drawdown_curves.png",
    )
    plt.close()
    plot_strategy_comparison_bars(
        results,
        metric="sharpe",
        save_path=output_dir / "sharpe_comparison.png",
    )
    plt.close()
    for result in results:
        plot_weights_over_time(
            result,
            asset_labels=asset_labels,
            save_path=output_dir / f"weights_{result.strategy_name}.png",
        )
        plt.close()
        plot_rolling_sharpe(
            result,
            risk_free_rate=risk_free_rate,
            trading_days_per_year=trading_days_per_year,
            save_path=output_dir / f"rolling_sharpe_{result.strategy_name}.png",
        )
        plt.close()
