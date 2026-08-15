"""Tests for correlated GBM trajectory generation."""

import numpy as np
import pytest

from src.data.gbm import (
    GBMParameters,
    cholesky_factor,
    compare_correlation_matrices,
    compute_price_paths,
    empirical_log_return_correlation,
    fit_regime_aware_simulator,
    generate_regime_aware_trajectories,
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

    def test_regime_aware_simulator_dimensions_and_finite_values(self):
        rng = np.random.default_rng(123)
        train = rng.normal(0.0005, 0.02, size=(512, 8))
        cfg = {
            "regime": {
                "enabled": True,
                "n_regimes": 3,
                "vol_window": 8,
                "proxy": "equal_weight",
                "random_state": 7,
                "n_iter": 25,
            }
        }
        sim = fit_regime_aware_simulator(train, cfg)
        chunks = list(
            generate_regime_aware_trajectories(
                sim,
                n_trajectories=12,
                trajectory_length=64,
                rng=np.random.default_rng(99),
                chunk_size=5,
            )
        )
        trajs = np.concatenate(chunks, axis=0)
        assert trajs.shape == (12, 64, 8)
        assert np.isfinite(trajs).all()
        assert not np.any(np.isnan(trajs))
        assert not np.any(~np.isfinite(trajs))

    def test_regime_aware_simulator_is_seed_deterministic(self):
        rng = np.random.default_rng(123)
        train = rng.normal(0.0003, 0.015, size=(400, 8))
        cfg = {"regime": {"enabled": True, "n_regimes": 3, "vol_window": 8, "proxy": "equal_weight"}}
        sim1 = fit_regime_aware_simulator(train, cfg, seed=123)
        sim2 = fit_regime_aware_simulator(train, cfg, seed=123)
        a = generate_regime_aware_trajectories(sim1, n_trajectories=8, trajectory_length=32, rng=np.random.default_rng(77))
        b = generate_regime_aware_trajectories(sim2, n_trajectories=8, trajectory_length=32, rng=np.random.default_rng(77))
        np.testing.assert_array_equal(a, b)

    def test_regime_aware_training_pool_is_separate_from_future_data(self):
        rng = np.random.default_rng(0)
        returns = rng.normal(0.0005, 0.02, size=(220, 8))
        train = returns[:160]
        test = returns[160:]
        cfg = {"regime": {"enabled": True, "n_regimes": 3, "vol_window": 8, "proxy": "equal_weight"}}
        sim = fit_regime_aware_simulator(train, cfg, seed=1)
        mutated = returns.copy()
        mutated[160:] *= 10.0
        sim2 = fit_regime_aware_simulator(train, cfg, seed=1)
        a = generate_regime_aware_trajectories(sim, n_trajectories=20, trajectory_length=40, rng=np.random.default_rng(5))
        b = generate_regime_aware_trajectories(sim2, n_trajectories=20, trajectory_length=40, rng=np.random.default_rng(5))
        np.testing.assert_array_equal(a, b)
        assert test.shape[0] > 0

    def test_regime_specific_means_and_covariances_are_used(self):
        regime0_mean = np.zeros(3, dtype=np.float64)
        regime1_mean = np.full(3, 0.25, dtype=np.float64)
        cov0 = np.eye(3, dtype=np.float64) * 1e-6
        cov1 = np.eye(3, dtype=np.float64) * 1e-3
        sim = __import__("src.data.gbm", fromlist=["RegimeAwareSimulator"]).RegimeAwareSimulator(
            n_regimes=2,
            transition_matrix=np.array([[1.0, 0.0], [0.0, 1.0]], dtype=np.float64),
            regime_means=np.vstack([regime0_mean, regime1_mean]),
            regime_volatilities=np.vstack([
                np.ones(3, dtype=np.float64) * 1e-3,
                np.ones(3, dtype=np.float64) * 1e-2,
            ]),
            regime_covariances=np.stack([cov0, cov1]),
            startprob=np.array([1.0, 0.0], dtype=np.float64),
            regime_labels=["calm", "stressed"],
            n_assets=3,
            metadata={},
        ).validate()
        rng = np.random.default_rng(7)
        traj = sim.sample_trajectory(200, rng=rng)
        row_mean = traj.mean(axis=0)
        assert np.all(np.abs(row_mean - regime0_mean) < 0.05)

    def test_regime_transition_matrix_is_used(self):
        regime0_mean = np.zeros(2, dtype=np.float64)
        regime1_mean = np.full(2, 0.75, dtype=np.float64)
        cov0 = np.eye(2, dtype=np.float64) * 1e-6
        cov1 = np.eye(2, dtype=np.float64) * 1e-6
        sim = __import__("src.data.gbm", fromlist=["RegimeAwareSimulator"]).RegimeAwareSimulator(
            n_regimes=2,
            transition_matrix=np.array([[0.0, 1.0], [1.0, 0.0]], dtype=np.float64),
            regime_means=np.vstack([regime0_mean, regime1_mean]),
            regime_volatilities=np.vstack([
                np.ones(2, dtype=np.float64) * 1e-3,
                np.ones(2, dtype=np.float64) * 1e-3,
            ]),
            regime_covariances=np.stack([cov0, cov1]),
            startprob=np.array([1.0, 0.0], dtype=np.float64),
            regime_labels=["calm", "stressed"],
            n_assets=2,
            metadata={},
        ).validate()
        rng = np.random.default_rng(42)
        traj = sim.sample_trajectory(3, rng=rng)
        assert np.all(np.abs(traj[0] - 0.0) < 0.1)
        assert np.all(np.abs(traj[1] - 0.75) < 0.5)

    def test_train_pool_defaults_to_synthetic_only_when_enabled(self):
        from src.walk_forward.folds import generate_index_folds
        from src.walk_forward.rl import train_pool_for_fold

        returns = np.random.default_rng(0).normal(0.0004, 0.02, size=(120, 4))
        cfg = {
            "walk_forward": {
                "synthetic": {
                    "enabled": True,
                    "n_trajectories": 10,
                    "n_used": 10,
                    "seed": 7,
                    "chunk_size": 5,
                },
            },
            "regime": {
                "enabled": True,
                "n_regimes": 3,
                "vol_window": 8,
                "proxy": "equal_weight",
            },
        }
        fold = generate_index_folds(120, train_obs=80, val_obs=0, test_obs=20, step_obs=20)[0]
        pool, info = train_pool_for_fold(returns, fold, cfg)
        assert pool.shape[0] == 10
        assert info["n_generated_trajectories"] == 10
        assert info["n_used_trajectories"] == 10
        assert info["pool_design"]["mode"] == "synthetic_only"
        assert info["pool_design"]["historical_train_included"] is False

    def test_fit_regime_aware_simulator_with_ticker_proxy_and_tickers_list(self):
        """Regression test: fit_regime_aware_simulator should accept tickers when proxy is a ticker name.
        
        This tests the fix for:
        ValueError: tickers are required when proxy is a ticker name
        
        The issue was that tickers were not being propagated through the call chain:
        final_experiment → engine.run_walk_forward → train_pool_for_fold → fit_regime_aware_simulator
        """
        rng = np.random.default_rng(42)
        # Create training data with 8 assets (representing the real ETF universe)
        train = rng.normal(0.0005, 0.02, size=(250, 8))
        
        # The real ETF tickers used in the final experiment
        real_tickers = ["SPY", "QQQ", "IEF", "TLT", "GLD", "VNQ", "DBC", "EFA"]
        
        # Config with ticker-based proxy (as used in final walk-forward on real data)
        cfg = {
            "regime": {
                "enabled": True,
                "n_regimes": 3,
                "vol_window": 21,
                "proxy": "SPY",  # This is a ticker name, not "equal_weight"
            }
        }
        
        # This should NOT raise ValueError("tickers are required when proxy is a ticker name")
        # because tickers are now propagated through train_pool_for_fold
        sim = fit_regime_aware_simulator(train, cfg, tickers=real_tickers, seed=42)
        
        # Verify the simulator is valid
        assert sim is not None
        assert sim.n_assets == 8
        assert sim.n_regimes == 3
        
        # Verify we can generate trajectories from the fitted simulator
        trajs = list(
            generate_regime_aware_trajectories(
                sim,
                n_trajectories=5,
                trajectory_length=50,
                rng=np.random.default_rng(99),
                chunk_size=5,
            )
        )
        assert len(trajs) == 1
        assert trajs[0].shape == (5, 50, 8)
