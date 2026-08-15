"""Tests for Markowitz optimization and estimation."""

import numpy as np
import pytest

from src.baselines.markowitz import (
    estimate_mu_cov,
    markowitz_weights,
    validate_covariance,
)


class TestMarkowitzOptimizer:
    def test_weights_sum_to_one(self):
        mu = np.array([0.08, 0.06, 0.04, 0.05])
        cov = np.diag([0.04, 0.03, 0.01, 0.02])
        w = markowitz_weights(mu, cov, risk_aversion=2.0)
        assert w.sum() == pytest.approx(1.0)

    def test_weights_non_negative(self):
        mu = np.array([0.10, 0.05, 0.03, 0.04])
        cov = np.diag([0.05, 0.04, 0.02, 0.03])
        w = markowitz_weights(mu, cov)
        assert np.all(w >= -1e-8)

    def test_max_position_constraint(self):
        mu = np.array([0.12, 0.04, 0.04, 0.04])
        cov = np.diag([0.04, 0.04, 0.04, 0.04])
        w = markowitz_weights(mu, cov, max_position_size=0.4)
        assert np.all(w <= 0.4 + 1e-8)
        assert w.sum() == pytest.approx(1.0)

    def test_covariance_validation_valid(self):
        cov = np.array([[0.04, 0.01], [0.01, 0.02]])
        validated = validate_covariance(cov, 2)
        assert validated.shape == (2, 2)

    def test_invalid_covariance_raises(self):
        bad = np.array([[1.0, 1.1], [1.1, 1.0]])
        with pytest.raises(ValueError, match="positive semidefinite"):
            validate_covariance(bad, 2)

    def test_estimate_mu_cov_shapes(self):
        rng = np.random.default_rng(0)
        returns = rng.normal(0, 0.01, (100, 4))
        mu, cov = estimate_mu_cov(returns, annualize=True)
        assert mu.shape == (4,)
        assert cov.shape == (4, 4)

    def test_estimate_requires_window(self):
        returns = np.array([[0.01, 0.02]])
        with pytest.raises(ValueError):
            estimate_mu_cov(returns)

    def test_optimizer_handles_valid_inputs(self):
        mu = np.array([0.08, 0.06, 0.04])
        cov = np.array([
            [0.04, 0.01, 0.005],
            [0.01, 0.03, 0.004],
            [0.005, 0.004, 0.02],
        ])
        w = markowitz_weights(mu, cov, risk_aversion=1.5)
        assert len(w) == 3
        assert np.isfinite(w).all()
