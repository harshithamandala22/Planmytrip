"""Tests for portfolio accounting utilities."""

import numpy as np
import pytest

from src.environment.accounting import (
    compute_portfolio_return,
    compute_slippage,
    compute_transaction_cost,
    compute_turnover,
    normalize_weights,
    update_portfolio_value,
    validate_position_constraint,
)


class TestAccounting:
    def test_normalize_weights_sum_to_one(self):
        w = np.array([0.3, 0.3, 0.3, 0.3, 0.3, 0.3, 0.3, 0.3])
        result = normalize_weights(w)
        np.testing.assert_almost_equal(result.sum(), 1.0)

    def test_normalize_equal_on_zero(self):
        w = np.zeros(8)
        result = normalize_weights(w)
        np.testing.assert_array_almost_equal(result, np.full(8, 0.125))

    def test_max_position_size_cap(self):
        w = np.array([10.0] * 8)
        result = normalize_weights(w, max_position_size=0.25)
        assert np.all(result <= 0.25 + 1e-10)
        np.testing.assert_almost_equal(result.sum(), 1.0)

    def test_turnover(self):
        prev = np.array([0.125] * 8)
        new = np.array([0.25, 0.25, 0.125, 0.125, 0.0625, 0.0625, 0.0625, 0.0625])
        turnover = compute_turnover(new, prev)
        expected = np.sum(np.abs(new - prev))
        assert turnover == pytest.approx(expected)

    def test_transaction_cost_bps(self):
        # 100% turnover at 10 bps = 0.001 (0.1%)
        cost = compute_transaction_cost(turnover=1.0, cost_bps=10.0)
        assert cost == pytest.approx(0.001)

    def test_portfolio_return(self):
        weights = np.array([0.5, 0.5, 0, 0, 0, 0, 0, 0])
        returns = np.array([0.01, -0.02, 0, 0, 0, 0, 0, 0])
        pr = compute_portfolio_return(weights, returns)
        assert pr == pytest.approx(-0.005)

    def test_update_portfolio_value(self):
        value = 100_000.0
        new_value = update_portfolio_value(value, portfolio_return=0.01, transaction_cost=0.001)
        expected = 100_000.0 * 1.01 * 0.999
        assert new_value == pytest.approx(expected)

    def test_concentrated_weight_is_capped(self):
        w = np.array([1.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0])
        result = normalize_weights(w, max_position_size=0.25)
        assert np.all(result <= 0.25 + 1e-10)
        np.testing.assert_almost_equal(result.sum(), 1.0)
        assert result[0] == pytest.approx(0.25)

    def test_infeasible_max_position_fails(self):
        with pytest.raises(ValueError, match="Infeasible"):
            validate_position_constraint(8, 0.1)
        with pytest.raises(ValueError, match="Infeasible"):
            normalize_weights(np.ones(8), max_position_size=0.1)

    def test_slippage_zero(self):
        assert compute_slippage(1.5, 0.0) == pytest.approx(0.0)

    def test_slippage_separate_from_transaction_cost(self):
        turnover = 0.8
        txn = compute_transaction_cost(turnover, cost_bps=10.0)
        slip = compute_slippage(turnover, slippage_rate=0.0005)
        assert txn == pytest.approx(0.0008)
        assert slip == pytest.approx(0.0004)
        assert slip != pytest.approx(txn)

    def test_update_portfolio_value_with_slippage(self):
        value = 100_000.0
        new_value = update_portfolio_value(
            value, portfolio_return=0.01, transaction_cost=0.001, slippage_cost=0.0005
        )
        expected = 100_000.0 * 1.01 * (1.0 - 0.001 - 0.0005)
        assert new_value == pytest.approx(expected)
