"""Tests for unified backtest engine."""

import numpy as np
import pytest

from src.evaluation.backtest import (
    BacktestConfig,
    BacktestState,
    drift_weights,
    run_backtest,
)


def _constant_returns(n: int = 100, n_assets: int = 4, daily_r: float = 0.001):
    return np.full((n, n_assets), daily_r, dtype=np.float64)


def _rebalance_equal(state: BacktestState, drifted: np.ndarray) -> np.ndarray:
    n = drifted.shape[0]
    return np.full(n, 1.0 / n)


def _hold(state: BacktestState, drifted: np.ndarray) -> np.ndarray:
    return drifted.copy()


class TestBacktest:
    def test_no_nans_in_output(self):
        returns_data = np.random.default_rng(0).normal(0, 0.01, (50, 4))
        result = run_backtest(returns_data, _rebalance_equal, config=BacktestConfig())
        assert np.isfinite(result.returns).all()
        assert np.isfinite(result.values).all()

    def test_portfolio_value_positive(self):
        returns_data = _constant_returns(50, 4, 0.0005)
        result = run_backtest(
            returns_data,
            _rebalance_equal,
            config=BacktestConfig(transaction_cost_bps=5.0),
        )
        assert np.all(result.values > 0)

    def test_transaction_costs_applied(self):
        rng = np.random.default_rng(0)
        returns_data = rng.normal(0.001, 0.002, (20, 4))
        low = run_backtest(
            returns_data, _rebalance_equal, config=BacktestConfig(transaction_cost_bps=1.0)
        )
        high = run_backtest(
            returns_data, _rebalance_equal, config=BacktestConfig(transaction_cost_bps=100.0)
        )
        assert high.metrics["final_value"] < low.metrics["final_value"]
        assert high.metrics["total_transaction_costs"] > low.metrics["total_transaction_costs"]

    def test_hold_zero_turnover(self):
        returns_data = np.random.default_rng(1).normal(0, 0.01, (30, 4))
        result = run_backtest(returns_data, _hold, config=BacktestConfig())
        assert np.allclose(result.turnovers, 0.0)

    def test_drift_weights_sum_to_one(self):
        w = np.array([0.25, 0.25, 0.25, 0.25])
        r = np.array([0.1, -0.05, 0.02, 0.0])
        drifted = drift_weights(w, r)
        assert drifted.sum() == pytest.approx(1.0)

    def test_consistent_accounting(self):
        returns_data = np.random.default_rng(2).normal(0.0003, 0.008, (60, 8))
        cfg = BacktestConfig(transaction_cost_bps=0.0)
        result = run_backtest(returns_data, _rebalance_equal, config=cfg)
        wealth = np.cumprod(1 + result.returns)
        expected_final = cfg.initial_portfolio_value * wealth[-1]
        assert result.values[-1] == pytest.approx(expected_final, rel=1e-6)

    def test_slippage_reported_separately(self):
        returns_data = np.random.default_rng(3).normal(0.001, 0.01, (25, 4))
        result = run_backtest(
            returns_data,
            _rebalance_equal,
            config=BacktestConfig(transaction_cost_bps=10.0, slippage_bps=5.0),
        )
        assert np.all(result.slippage_costs >= -1e-15)
        assert np.sum(result.slippage_costs) > 0
        assert not np.allclose(result.slippage_costs, result.transaction_costs)

    def test_positive_slippage_reduces_wealth(self):
        returns_data = np.random.default_rng(4).normal(0.0005, 0.008, (30, 4))
        none = run_backtest(
            returns_data, _rebalance_equal, config=BacktestConfig(slippage_bps=0.0)
        )
        some = run_backtest(
            returns_data, _rebalance_equal, config=BacktestConfig(slippage_bps=20.0)
        )
        assert some.metrics["final_value"] < none.metrics["final_value"]
        assert np.allclose(none.slippage_costs, 0.0)
        assert np.sum(some.slippage_costs) > 0
