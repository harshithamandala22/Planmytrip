"""Portfolio performance metrics.

All metrics are computed from the **net daily return series** produced by the
backtest engine (gross asset return minus transaction costs and slippage).

Formulas (T = number of trading days, rf = annual risk-free rate):

Cumulative return:
    prod(1 + r_t) - 1

CAGR (compound annual growth rate):
    prod(1 + r_t) ** (252 / T) - 1

Annualized volatility:
    std(r_t, ddof=1) * sqrt(252)

Sharpe ratio:
    mean(r_t - rf/252) / std(r_t - rf/252, ddof=1) * sqrt(252)

Sortino ratio (downside deviation uses only negative excess returns):
    mean(r_t - rf/252) / sqrt(mean(min(r_t - rf/252, 0)^2)) * sqrt(252)

Maximum drawdown (from wealth curve W_t = prod(1 + r)):
    max_t (peak_t - W_t) / peak_t

Calmar ratio:
    CAGR / max_drawdown

Historical CVaR (Expected Shortfall at confidence level alpha):
    mean of returns in the worst (1 - alpha) tail
    (more negative = worse). This reporting metric is not the positive-loss
    CVaR used for Phase 8 reward penalties; see docs/risk_controls.md.
"""

from __future__ import annotations

import numpy as np


def cumulative_return(returns: np.ndarray) -> float:
    """Total cumulative return over the period."""
    if len(returns) == 0:
        return 0.0
    return float(np.prod(1.0 + returns) - 1.0)


def cagr(
    returns: np.ndarray,
    trading_days_per_year: int = 252,
) -> float:
    """Compound annual growth rate from net daily returns."""
    n = len(returns)
    if n == 0:
        return 0.0
    total_return = np.prod(1.0 + returns)
    years = n / trading_days_per_year
    if years <= 0 or total_return <= 0:
        return 0.0
    return float(total_return ** (1.0 / years) - 1.0)


def annualized_volatility(
    returns: np.ndarray,
    trading_days_per_year: int = 252,
) -> float:
    """Annualized standard deviation of daily returns."""
    if len(returns) < 2:
        return 0.0
    return float(np.std(returns, ddof=1) * np.sqrt(trading_days_per_year))


def sharpe_ratio(
    returns: np.ndarray,
    risk_free_rate: float = 0.02,
    trading_days_per_year: int = 252,
) -> float:
    """Annualized Sharpe ratio on excess daily returns."""
    if len(returns) < 2:
        return 0.0
    daily_rf = risk_free_rate / trading_days_per_year
    excess = returns - daily_rf
    std = np.std(excess, ddof=1)
    if std == 0:
        return 0.0
    return float(np.mean(excess) / std * np.sqrt(trading_days_per_year))


def sortino_ratio(
    returns: np.ndarray,
    risk_free_rate: float = 0.02,
    trading_days_per_year: int = 252,
) -> float:
    """Annualized Sortino ratio using downside deviation of excess returns."""
    if len(returns) < 2:
        return 0.0
    daily_rf = risk_free_rate / trading_days_per_year
    excess = returns - daily_rf
    downside = excess[excess < 0]
    if len(downside) == 0:
        return float("inf") if np.mean(excess) > 0 else 0.0
    downside_std = np.sqrt(np.mean(downside**2))
    if downside_std == 0:
        return 0.0
    return float(np.mean(excess) / downside_std * np.sqrt(trading_days_per_year))


def maximum_drawdown(returns: np.ndarray) -> float:
    """Maximum drawdown from cumulative wealth curve."""
    if len(returns) == 0:
        return 0.0
    wealth = np.cumprod(1.0 + returns)
    peak = np.maximum.accumulate(wealth)
    drawdowns = (peak - wealth) / peak
    return float(np.max(drawdowns))


def calmar_ratio(
    returns: np.ndarray,
    trading_days_per_year: int = 252,
) -> float:
    """Calmar ratio = CAGR / maximum drawdown."""
    mdd = maximum_drawdown(returns)
    if mdd == 0:
        return 0.0
    return cagr(returns, trading_days_per_year) / mdd


def historical_cvar(
    returns: np.ndarray,
    confidence_level: float = 0.95,
) -> float:
    """Historical CVaR (Expected Shortfall).

    Returns the mean of daily returns in the worst (1 - confidence_level) tail.
    Negative values indicate losses. Full CVaR-aware rewards arrive in Phase 8.
    """
    if len(returns) == 0:
        return 0.0
    alpha = 1.0 - confidence_level
    threshold = np.quantile(returns, alpha)
    tail = returns[returns <= threshold]
    if len(tail) == 0:
        return float(threshold)
    return float(np.mean(tail))


def compute_all_metrics(
    returns: np.ndarray,
    turnovers: np.ndarray | None = None,
    risk_free_rate: float = 0.02,
    trading_days_per_year: int = 252,
    confidence_level: float = 0.95,
    transaction_costs: np.ndarray | None = None,
    final_value: float | None = None,
) -> dict[str, float]:
    """Compute standardized performance metrics for any strategy."""
    metrics: dict[str, float] = {
        "cumulative_return": cumulative_return(returns),
        "cagr": cagr(returns, trading_days_per_year),
        "volatility": annualized_volatility(returns, trading_days_per_year),
        "sharpe": sharpe_ratio(returns, risk_free_rate, trading_days_per_year),
        "sortino": sortino_ratio(returns, risk_free_rate, trading_days_per_year),
        "max_drawdown": maximum_drawdown(returns),
        "calmar": calmar_ratio(returns, trading_days_per_year),
        "cvar": historical_cvar(returns, confidence_level),
    }
    if turnovers is not None and len(turnovers) > 0:
        metrics["avg_turnover"] = float(np.mean(turnovers))
        metrics["total_turnover"] = float(np.sum(turnovers))
    else:
        metrics["avg_turnover"] = 0.0
        metrics["total_turnover"] = 0.0
    if transaction_costs is not None and len(transaction_costs) > 0:
        metrics["total_transaction_costs"] = float(np.sum(transaction_costs))
        metrics["avg_transaction_costs"] = float(np.mean(transaction_costs))
    else:
        metrics["total_transaction_costs"] = 0.0
        metrics["avg_transaction_costs"] = 0.0
    if final_value is not None:
        metrics["final_value"] = float(final_value)
    return metrics
