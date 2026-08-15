"""Tests for SAC agent integration (short training only)."""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pytest
from stable_baselines3 import SAC

from src.agents.ppo import make_env, make_vec_env
from src.agents.ppo_data import generate_train_eval_returns
from src.agents.sac import (
    create_sac,
    evaluate_sac,
    load_sac,
    overlay_sac_smoke_config,
    rollout_sac,
    train_sac,
)
from src.environment.portfolio_env import build_observation
from src.utils.config import get_project_root, load_config


def _tiny_sac_config():
    cfg = overlay_sac_smoke_config(load_config(get_project_root() / "configs" / "default.yaml"))
    cfg["sac"]["total_timesteps"] = 256
    cfg["sac"]["buffer_size"] = 1000
    cfg["sac"]["learning_starts"] = 64
    cfg["sac"]["batch_size"] = 32
    cfg["sac"]["gradient_steps"] = 1
    cfg["sac"]["train_freq"] = 1
    cfg["sac"]["n_envs"] = 1
    cfg["environment"]["lookback_window"] = 5
    return cfg


@pytest.fixture(scope="module")
def tiny_data():
    cfg = _tiny_sac_config()
    train, eval_path = generate_train_eval_returns(
        cfg,
        n_train=2,
        train_length=80,
        train_seed=11,
        eval_seed=12,
        eval_length=80,
    )
    return cfg, train, eval_path


class TestSACConfig:
    def test_config_loads_sac_section(self):
        cfg = load_config(get_project_root() / "configs" / "default.yaml")
        assert "sac" in cfg
        required = [
            "learning_rate",
            "buffer_size",
            "learning_starts",
            "batch_size",
            "gamma",
            "tau",
            "train_freq",
            "gradient_steps",
            "ent_coef",
            "net_arch",
            "total_timesteps",
            "seeds",
            "checkpoint_path",
        ]
        for key in required:
            assert key in cfg["sac"]
        assert cfg["sac"]["eval"]["seed"] != cfg["sac"]["train"]["seed"]
        assert cfg["environment"]["lookback_window"] == 20
        assert cfg["sac"]["eval"]["seed"] == cfg["ppo"]["eval"]["seed"]


class TestSACEnvCompatibility:
    def test_model_creation(self, tiny_data):
        cfg, train, _ = tiny_data
        vec = make_vec_env(train, cfg, n_envs=1, seed=0)
        model = create_sac(vec, cfg, seed=0)
        assert isinstance(model, SAC)
        vec.close()

    def test_observation_action_shapes_match_ppo(self, tiny_data):
        cfg, train, _ = tiny_data
        env = make_env(train[0], cfg, seed=0)
        obs, _ = env.reset(seed=0)
        lookback = cfg["environment"]["lookback_window"]
        n_assets = train.shape[-1]
        assert obs.shape == (lookback * n_assets + n_assets,)
        assert env.action_space.shape == (n_assets,)
        assert np.isfinite(obs).all()

    def test_finite_rewards(self, tiny_data):
        cfg, train, _ = tiny_data
        env = make_env(train[0], cfg, seed=0)
        obs, _ = env.reset(seed=0)
        while True:
            action = env.action_space.sample()
            obs, reward, terminated, truncated, _ = env.step(action)
            assert np.isfinite(reward)
            assert np.isfinite(obs).all()
            if terminated or truncated:
                break


@pytest.fixture(scope="module")
def trained_sac(tiny_data, tmp_path_factory):
    cfg, train, eval_path = tiny_data
    result = train_sac(
        train,
        cfg,
        seed=0,
        total_timesteps=256,
        output_dir=tmp_path_factory.mktemp("sac_run"),
    )
    return cfg, eval_path, result


class TestSACTrainEval:
    def test_short_train_save_load_and_eval(self, trained_sac):
        cfg, eval_path, result = trained_sac
        assert Path(result["checkpoint_path"]).exists()
        loaded = load_sac(result["checkpoint_path"])

        bt = evaluate_sac(loaded, eval_path, cfg, deterministic=True)
        assert np.isfinite(bt.returns).all()
        assert np.isfinite(bt.values).all()
        assert bt.metrics["final_value"] > 0

        roll = rollout_sac(loaded, eval_path, cfg, seed=3, deterministic=True)
        assert np.isfinite(roll["rewards"]).all()
        assert np.isfinite(roll["returns"]).all()

    def test_deterministic_evaluation(self, trained_sac):
        cfg, eval_path, result = trained_sac
        model = load_sac(result["checkpoint_path"])
        a = evaluate_sac(model, eval_path, cfg, deterministic=True)
        b = evaluate_sac(model, eval_path, cfg, deterministic=True)
        np.testing.assert_allclose(a.returns, b.returns)
        np.testing.assert_allclose(a.values, b.values)

    def test_observation_identical_to_env(self, tiny_data):
        cfg, train, _ = tiny_data
        env = make_env(train[0], cfg, seed=0)
        obs, _ = env.reset(seed=0)
        rebuilt = build_observation(
            env.returns_data,
            env.current_step,
            env.lookback_window,
            env.weights,
        )
        np.testing.assert_array_equal(obs, rebuilt)
