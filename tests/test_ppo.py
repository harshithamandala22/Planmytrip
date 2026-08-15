"""Tests for PPO agent integration (short training only)."""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pytest

from src.agents.ppo import (
    evaluate_ppo,
    load_ppo,
    make_env,
    rollout_env,
    train_ppo,
)
from src.agents.ppo_data import generate_train_eval_returns, overlay_ppo_smoke_config
from src.environment.accounting import normalize_weights
from src.environment.portfolio_env import PortfolioEnv, build_observation
from src.utils.config import get_project_root, load_config


def _tiny_ppo_config():
    cfg = overlay_ppo_smoke_config(load_config(get_project_root() / "configs" / "default.yaml"))
    cfg["ppo"]["total_timesteps"] = 128
    cfg["ppo"]["n_steps"] = 64
    cfg["ppo"]["batch_size"] = 32
    cfg["ppo"]["n_epochs"] = 1
    cfg["ppo"]["n_envs"] = 1
    cfg["environment"]["lookback_window"] = 5
    return cfg


@pytest.fixture(scope="module")
def tiny_data():
    cfg = _tiny_ppo_config()
    train, eval_path = generate_train_eval_returns(
        cfg,
        n_train=2,
        train_length=80,
        train_seed=1,
        eval_seed=2,
        eval_length=80,
    )
    return cfg, train, eval_path


class TestPPOConfig:
    def test_config_loads_ppo_section(self):
        cfg = load_config(get_project_root() / "configs" / "default.yaml")
        assert "ppo" in cfg
        assert cfg["environment"]["lookback_window"] == 20
        required = [
            "learning_rate",
            "n_steps",
            "batch_size",
            "gamma",
            "gae_lambda",
            "clip_range",
            "ent_coef",
            "net_arch",
            "total_timesteps",
            "seeds",
            "checkpoint_path",
        ]
        for key in required:
            assert key in cfg["ppo"]
        assert cfg["ppo"]["eval"]["seed"] != cfg["ppo"]["train"]["seed"]


class TestPPOEnvCompatibility:
    def test_observation_and_action_shapes(self, tiny_data):
        cfg, train, _ = tiny_data
        env = make_env(train[0], cfg, seed=0)
        obs, _ = env.reset(seed=0)
        lookback = cfg["environment"]["lookback_window"]
        n_assets = train.shape[-1]
        assert obs.shape == (lookback * n_assets + n_assets,)
        assert env.action_space.shape == (n_assets,)
        assert env.observation_space.shape == obs.shape

    def test_action_normalization(self, tiny_data):
        cfg, train, _ = tiny_data
        env = make_env(train[0], cfg, seed=0)
        env.reset(seed=0)
        raw = np.array([-1.0, 5.0, 0.0, 0.2, 0.2, 0.2, 0.2, 0.2], dtype=np.float64)
        _, _, _, _, info = env.step(raw)
        w = info["weights"]
        assert np.all(w >= -1e-8)
        assert w.sum() == pytest.approx(1.0)
        np.testing.assert_allclose(w, normalize_weights(raw, cfg["environment"]["max_position_size"]))

    def test_finite_rewards_no_nans(self, tiny_data):
        cfg, train, _ = tiny_data
        env = make_env(train[0], cfg, seed=0)
        obs, _ = env.reset(seed=0)
        while True:
            action = env.action_space.sample()
            obs, reward, terminated, truncated, info = env.step(action)
            assert np.isfinite(reward)
            assert np.isfinite(obs).all()
            assert np.isfinite(info["portfolio_value"])
            if terminated or truncated:
                break


class TestNoLookahead:
    def test_observation_excludes_current_return(self):
        returns = np.arange(50 * 8, dtype=np.float64).reshape(50, 8) / 1e4
        env = PortfolioEnv(returns, lookback_window=5)
        obs, _ = env.reset()
        np.testing.assert_allclose(obs[:40], returns[0:5].flatten())
        assert returns[5, 0] not in obs[:40]
        obs2, _, _, _, _ = env.step(np.ones(8) / 8)
        np.testing.assert_allclose(obs2[:40], returns[1:6].flatten())
        assert returns[6, 0] not in obs2[:40]

    def test_build_observation_matches_env(self):
        returns = np.arange(30 * 8, dtype=np.float64).reshape(30, 8) / 1e4
        env = PortfolioEnv(returns, lookback_window=5)
        obs, _ = env.reset()
        rebuilt = build_observation(returns, env.current_step, 5, env.weights)
        np.testing.assert_array_equal(obs, rebuilt)

    def test_policy_observation_excludes_return_t(self):
        returns = np.arange(40 * 8, dtype=np.float64).reshape(40, 8) / 1e4
        t = 10
        L = 5
        w = np.full(8, 0.125)
        obs = build_observation(returns, t, L, w)
        np.testing.assert_allclose(obs[:40], returns[t - L : t].flatten())
        assert not np.allclose(obs[:8], returns[t])


@pytest.fixture(scope="module")
def trained_ppo(tiny_data, tmp_path_factory):
    cfg, train, eval_path = tiny_data
    result = train_ppo(
        train,
        cfg,
        seed=0,
        total_timesteps=128,
        output_dir=tmp_path_factory.mktemp("ppo_run"),
    )
    return cfg, eval_path, result


class TestPPOTrainEval:
    def test_short_train_save_load_and_eval(self, trained_ppo):
        cfg, eval_path, result = trained_ppo
        assert Path(result["checkpoint_path"]).exists()
        loaded = load_ppo(result["checkpoint_path"])

        bt = evaluate_ppo(loaded, eval_path, cfg, deterministic=True)
        assert np.isfinite(bt.returns).all()
        assert np.isfinite(bt.values).all()
        assert bt.metrics["final_value"] > 0

        roll = rollout_env(loaded, eval_path, cfg, seed=3, deterministic=True)
        assert np.isfinite(roll["rewards"]).all()
        assert np.isfinite(roll["returns"]).all()

    def test_deterministic_evaluation(self, trained_ppo):
        cfg, eval_path, result = trained_ppo
        model = load_ppo(result["checkpoint_path"])
        a = evaluate_ppo(model, eval_path, cfg, deterministic=True)
        b = evaluate_ppo(model, eval_path, cfg, deterministic=True)
        np.testing.assert_allclose(a.returns, b.returns)
        np.testing.assert_allclose(a.values, b.values)

    def test_train_eval_seeds_must_differ(self):
        cfg = _tiny_ppo_config()
        with pytest.raises(ValueError, match="seeds must differ"):
            generate_train_eval_returns(
                cfg,
                n_train=1,
                train_length=40,
                train_seed=5,
                eval_seed=5,
                eval_length=40,
            )
