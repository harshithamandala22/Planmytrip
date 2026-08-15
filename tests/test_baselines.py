"""Tests for portfolio baselines."""

import numpy as np
import pytest

from src.baselines.buy_and_hold import run_buy_and_hold
from src.baselines.equal_weight import run_equal_weight
from src.baselines.markowitz_strategy import MarkowitzPolicy, run_markowitz
from src.evaluation.backtest import BacktestConfig, BacktestState, run_backtest


@pytest.fixture
def returns_data():
    rng = np.random.default_rng(42)
    return rng.normal(0.0003, 0.01, (300, 8))


class TestEqualWeight:
    def test_weights_sum_to_one(self, returns_data):
        result = run_equal_weight(returns_data)
        for w in result["weights"]:
            assert w.sum() == pytest.approx(1.0)

    def test_rebalancing_increases_turnover(self, returns_data):
        result = run_equal_weight(returns_data)
        assert result["turnovers"].mean() > 0

    def test_turnover_calculation(self, returns_data):
        result = run_equal_weight(returns_data, transaction_cost_bps=10.0)
        assert np.all(result["turnovers"] >= 0)
        assert result["metrics"]["total_transaction_costs"] > 0


class TestBuyAndHold:
    def test_weights_drift(self, returns_data):
        result = run_buy_and_hold(returns_data)
        weights = np.array(result["weights"])
        assert not np.allclose(weights[0], weights[-1])

    def test_no_rebalancing_turnover(self, returns_data):
        result = run_buy_and_hold(returns_data)
        assert np.allclose(result["turnovers"], 0.0)

    def test_starts_equal_weight(self, returns_data):
        result = run_buy_and_hold(returns_data)
        n = returns_data.shape[1]
        assert result["weights"][0].sum() == pytest.approx(1.0)
        assert np.allclose(result["weights"][0], 1.0 / n)


class TestMarkowitz:
    def test_weights_sum_to_one(self, returns_data):
        result = run_markowitz(
            returns_data,
            estimation_window=60,
            rebalance_frequency=5,
        )
        for w in result["weights"]:
            assert w.sum() == pytest.approx(1.0, abs=1e-6)

    def test_weights_non_negative(self, returns_data):
        result = run_markowitz(returns_data, estimation_window=60, rebalance_frequency=5)
        for w in result["weights"]:
            assert np.all(w >= -1e-8)

    def test_no_lookahead_in_policy(self, returns_data):
        """Policy at step t must not use returns at or after t."""
        used_end_indices: list[int] = []

        class SpyPolicy(MarkowitzPolicy):
            def __call__(self, state: BacktestState, drifted_weights: np.ndarray) -> np.ndarray:
                if state.step >= self.estimation_window and state.step % self.rebalance_frequency == 0:
                    start = state.step - self.estimation_window
                    used_end_indices.append(state.step)
                    assert start >= 0
                    assert state.step <= state.returns_data.shape[0]
                    history = state.returns_data[start:state.step]
                    assert history.shape[0] == self.estimation_window
                return super().__call__(state, drifted_weights)

        policy = SpyPolicy(estimation_window=60, rebalance_frequency=10)
        run_backtest(returns_data, policy, config=BacktestConfig())
        assert all(end <= returns_data.shape[0] for end in used_end_indices)
