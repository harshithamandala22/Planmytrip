"""Tests for performance metrics."""

import numpy as np
import pytest

from src.evaluation.metrics import (
    annualized_volatility,
    cagr,
    calmar_ratio,
    compute_all_metrics,
    cumulative_return,
    historical_cvar,
    maximum_drawdown,
    sharpe_ratio,
    sortino_ratio,
)


class TestMetrics:
    def test_cumulative_return(self):
        returns = np.array([0.01, -0.005, 0.02])
        cr = cumulative_return(returns)
        expected = (1.01 * 0.995 * 1.02) - 1
        assert abs(cr - expected) < 1e-10

    def test_cagr_positive(self):
        returns = np.full(252, 0.001)
        rate = cagr(returns, trading_days_per_year=252)
        assert rate > 0

    def test_max_drawdown(self):
        returns = np.array([0.1, -0.15, 0.05, -0.2, 0.1])
        mdd = maximum_drawdown(returns)
        assert 0 < mdd <= 1.0

    def test_sharpe_finite(self):
        rng = np.random.default_rng(0)
        returns = rng.normal(0.0003, 0.01, 252)
        sr = sharpe_ratio(returns, risk_free_rate=0.02)
        assert np.isfinite(sr)

    def test_sortino_finite(self):
        rng = np.random.default_rng(0)
        returns = rng.normal(0.0003, 0.01, 252)
        so = sortino_ratio(returns, risk_free_rate=0.02)
        assert np.isfinite(so)

    def test_compute_all_metrics_keys(self):
        rng = np.random.default_rng(0)
        returns = rng.normal(0.0003, 0.01, 252)
        turnovers = rng.uniform(0, 0.1, 252)
        txn = rng.uniform(0, 0.0001, 252)
        metrics = compute_all_metrics(
            returns, turnovers, transaction_costs=txn, final_value=105000.0
        )
        expected_keys = {
            "cumulative_return",
            "cagr",
            "volatility",
            "sharpe",
            "sortino",
            "max_drawdown",
            "calmar",
            "cvar",
            "avg_turnover",
            "total_turnover",
            "total_transaction_costs",
            "avg_transaction_costs",
            "final_value",
        }
        assert set(metrics.keys()) == expected_keys

    def test_cagr_known_values(self):
        daily = 0.001
        returns = np.full(252, daily)
        rate = cagr(returns, trading_days_per_year=252)
        expected = (1 + daily) ** 252 - 1
        assert rate == pytest.approx(expected, rel=1e-4)

    def test_volatility_known(self):
        returns = np.array([0.01, -0.01, 0.01, -0.01] * 63)
        vol = annualized_volatility(returns, trading_days_per_year=252)
        assert vol > 0
        assert np.isfinite(vol)

    def test_calmar_known(self):
        returns = np.full(252, 0.0005)
        cal = calmar_ratio(returns)
        assert np.isfinite(cal)

    def test_cvar_finite(self):
        rng = np.random.default_rng(0)
        returns = rng.normal(0, 0.01, 200)
        cv = historical_cvar(returns, confidence_level=0.95)
        assert np.isfinite(cv)

    def test_empty_returns(self):
        returns = np.array([])
        assert cumulative_return(returns) == 0.0
        assert maximum_drawdown(returns) == 0.0
