"""Tests for PortfolioEnv."""

import numpy as np
import pytest

from src.data.gbm import generate_trajectory
from src.environment.portfolio_env import PortfolioEnv


@pytest.fixture
def sample_returns():
    rng = np.random.default_rng(42)
    mu = np.array([0.08] * 8)
    sigma = np.array([0.16] * 8)
    return generate_trajectory(mu, sigma, trajectory_length=300, dt=1 / 252, rng=rng)


class TestPortfolioEnv:
    def test_reset(self, sample_returns):
        env = PortfolioEnv(sample_returns, lookback_window=5, seed=0)
        obs, info = env.reset()
        assert obs.shape == (5 * 8 + 8,)
        assert info["portfolio_value"] == 100_000.0
        assert len(info["weights"]) == 8
        np.testing.assert_almost_equal(info["weights"].sum(), 1.0)

    def test_step_advances(self, sample_returns):
        env = PortfolioEnv(sample_returns, lookback_window=5, seed=0)
        env.reset()
        action = np.ones(8) / 8
        obs, reward, terminated, truncated, info = env.step(action)
        assert isinstance(reward, float)
        assert not truncated
        assert "turnover" in info
        assert "portfolio_return" in info

    def test_episode_terminates(self, sample_returns):
        env = PortfolioEnv(sample_returns, lookback_window=5, seed=0)
        env.reset()
        action = np.ones(8) / 8
        done = False
        steps = 0
        while not done:
            _, _, terminated, truncated, _ = env.step(action)
            done = terminated or truncated
            steps += 1
        assert steps == 300 - 5  # starts at lookback_window, runs until n_steps

    def test_random_agent_runs(self, sample_returns):
        env = PortfolioEnv(sample_returns, lookback_window=5, seed=0)
        obs, _ = env.reset(seed=0)
        total_reward = 0.0
        terminated = truncated = False
        while not (terminated or truncated):
            action = env.action_space.sample()
            obs, reward, terminated, truncated, info = env.step(action)
            total_reward += reward
            assert np.isfinite(reward)
        assert len(env.return_history) > 0
        assert len(env.value_history) > 1

    def test_insufficient_data_raises(self):
        returns = np.random.randn(3, 8)
        with pytest.raises(ValueError, match="at least"):
            PortfolioEnv(returns, lookback_window=5)

    def test_transaction_cost_increases_with_turnover(self, sample_returns):
        env_low = PortfolioEnv(
            sample_returns, lookback_window=5, transaction_cost_bps=50, seed=0
        )
        env_high = PortfolioEnv(
            sample_returns, lookback_window=5, transaction_cost_bps=500, seed=0
        )
        for env in (env_low, env_high):
            env.reset(seed=0)

        # Large rebalance action
        action = np.array([0.7, 0.05, 0.05, 0.05, 0.05, 0.025, 0.025, 0.025])
        _, r_low, _, _, info_low = env_low.step(action)
        _, r_high, _, _, info_high = env_high.step(action)
        assert info_high["txn_cost"] > info_low["txn_cost"]
        assert r_high < r_low
