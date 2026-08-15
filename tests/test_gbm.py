"""Tests for correlated GBM trajectory generation."""

import numpy as np
import pytest

from src.data.gbm import (
    GBMParameters,
    cholesky_factor,
    compare_correlation_matrices,
    compute_price_paths,
    empirical_log_return_correlation,
    generate_trajectory,
    generate_trajectories,
    validate_correlation_matrix,
    validate_gbm_params,
)
from src.utils.reproducibility import set_seed


MU = np.array([0.08, 0.10, 0.03, 0.04, 0.05, 0.07, 0.04, 0.06])
SIGMA = np.array([0.16, 0.22, 0.06, 0.12, 0.15, 0.18, 0.20, 0.17])
DT = 1 / 252

CORR = np.array([
    [1.00, 0.90, 0.20, 0.10, 0.00, 0.60, 0.30, 0.70],
    [0.90, 1.00, 0.15, 0.05, -0.05, 0.55, 0.25, 0.65],
    [0.20, 0.15, 1.00, 0.80, -0.05, 0.15, 0.10, 0.20],
    [0.10, 0.05, 0.80, 1.00, -0.10, 0.10, 0.05, 0.15],
    [0.00, -0.05, -0.05, -0.10, 1.00, 0.10, 0.20, 0.05],
    [0.60, 0.55, 0.15, 0.10, 0.10, 1.00, 0.25, 0.50],
    [0.30, 0.25, 0.10, 0.05, 0.20, 0.25, 1.00, 0.35],
    [0.70, 0.65, 0.20, 0.15, 0.05, 0.50, 0.35, 1.00],
])


class TestGBM:
    def test_validate_params(self):
        validate_gbm_params(MU, SIGMA, 8)

    def test_validate_params_mismatch_raises(self):
        with pytest.raises(ValueError, match="volatilities"):
            validate_gbm_params(MU, SIGMA[:4], 8)

    def test_validate_negative_vol_raises(self):
        bad_sigma = SIGMA.copy()
        bad_sigma[-1] = -0.1
        with pytest.raises(ValueError, match="positive"):
            validate_gbm_params(MU, bad_sigma, 8)

    def test_trajectory_shape(self):
        rng = set_seed(42)
        traj = generate_trajectory(MU, SIGMA, trajectory_length=252, dt=DT, rng=rng)
        assert traj.shape == (252, 8)

    def test_trajectory_shape_correlated(self):
        rng = np.random.default_rng(42)
        traj = generate_trajectory(
            MU, SIGMA, 252, DT, rng, correlation_matrix=CORR
        )
        assert traj.shape == (252, 8)

    def test_reproducibility(self):
        rng1 = np.random.default_rng(123)
        rng2 = np.random.default_rng(123)
        t1 = generate_trajectory(MU, SIGMA, 100, DT, rng1, correlation_matrix=CORR)
        t2 = generate_trajectory(MU, SIGMA, 100, DT, rng2, correlation_matrix=CORR)
        np.testing.assert_array_equal(t1, t2)

    def test_different_seeds_differ(self):
        t1 = generate_trajectory(
            MU, SIGMA, 100, DT, np.random.default_rng(1), correlation_matrix=CORR
        )
        t2 = generate_trajectory(
            MU, SIGMA, 100, DT, np.random.default_rng(2), correlation_matrix=CORR
        )
        assert not np.array_equal(t1, t2)

    def test_chunked_generation(self):
        rng = np.random.default_rng(0)
        gen = generate_trajectories(
            MU, SIGMA, n_trajectories=25, trajectory_length=50, dt=DT,
            rng=rng, chunk_size=10, correlation_matrix=CORR,
        )
        chunks = list(gen)
        assert len(chunks) == 3
        assert chunks[0].shape == (10, 50, 8)
        assert chunks[2].shape == (5, 50, 8)

    def test_chunked_matches_dense(self):
        rng1 = np.random.default_rng(99)
        dense = generate_trajectories(
            MU, SIGMA, 25, 50, DT, rng1, chunk_size=None, correlation_matrix=CORR
        )
        rng2 = np.random.default_rng(99)
        chunks = list(
            generate_trajectories(
                MU, SIGMA, 25, 50, DT, rng2, chunk_size=10, correlation_matrix=CORR
            )
        )
        np.testing.assert_array_equal(dense, np.concatenate(chunks, axis=0))

    def test_heterogeneous_params(self):
        rng = np.random.default_rng(99)
        traj = generate_trajectory(MU, SIGMA, 1000, DT, rng, correlation_matrix=CORR)
        stds = traj.std(axis=0)
        assert stds[1] > stds[2]

    def test_positive_prices(self):
        rng = np.random.default_rng(7)
        returns = generate_trajectory(MU, SIGMA, 500, DT, rng, correlation_matrix=CORR)
        prices = compute_price_paths(returns, initial_prices=np.full(8, 100.0))
        assert np.all(prices > 0)

    def test_correlation_matrix_validation_valid(self):
        validated = validate_correlation_matrix(CORR, 8)
        np.testing.assert_allclose(validated, CORR)

    def test_correlation_matrix_not_symmetric_raises(self):
        bad = CORR.copy()
        bad[0, 1] = 0.5
        with pytest.raises(ValueError, match="symmetric"):
            validate_correlation_matrix(bad, 8)

    def test_correlation_matrix_bad_diagonal_raises(self):
        bad = CORR.copy()
        bad[0, 0] = 0.5
        with pytest.raises(ValueError, match="diagonal"):
            validate_correlation_matrix(bad, 8)

    def test_correlation_matrix_not_psd_raises(self):
        bad = np.ones((3, 3))  # not PSD
        with pytest.raises(ValueError, match="positive definite"):
            validate_correlation_matrix(bad, 3)

    def test_cholesky_factor(self):
        l = cholesky_factor(CORR)
        np.testing.assert_allclose(l @ l.T, CORR, atol=1e-10)

    def test_empirical_correlation_approximates_target(self):
        rng = np.random.default_rng(2024)
        chunks = list(
            generate_trajectories(
                MU, SIGMA, n_trajectories=200, trajectory_length=504, dt=DT,
                rng=rng, chunk_size=50, correlation_matrix=CORR,
            )
        )
        trajs = np.concatenate(chunks, axis=0)
        emp = empirical_log_return_correlation(trajs)
        stats = compare_correlation_matrices(emp, CORR)
        assert stats["max_abs_error"] < 0.08
        assert stats["mean_abs_error"] < 0.04

    def test_gbm_parameters_from_config(self):
        config = {
            "gbm": {
                "n_assets": 8,
                "expected_returns": MU.tolist(),
                "volatilities": SIGMA.tolist(),
                "initial_prices": [100.0] * 8,
                "trajectory_length": 252,
                "dt": DT,
                "correlation_matrix": CORR.tolist(),
            }
        }
        params = GBMParameters.from_config(config)
        assert params.n_assets == 8
        assert params.cholesky_factor is not None

    def test_independent_mode_backward_compatible(self):
        rng1 = np.random.default_rng(42)
        rng2 = np.random.default_rng(42)
        t1 = generate_trajectory(MU, SIGMA, 50, DT, rng1)
        t2 = generate_trajectory(MU, SIGMA, 50, DT, rng2, correlation_matrix=None)
        np.testing.assert_array_equal(t1, t2)

    def test_per_asset_initial_prices(self):
        rng = np.random.default_rng(0)
        returns = generate_trajectory(MU, SIGMA, 10, DT, rng, correlation_matrix=CORR)
        init = np.array([100, 110, 90, 105, 95, 100, 100, 100], dtype=float)
        prices = compute_price_paths(returns, init)
        assert prices.shape == (10, 8)
        assert np.all(prices > 0)
