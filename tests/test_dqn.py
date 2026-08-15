"""Tests for discrete allocations, DQN wrapper, and short DQN training."""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pytest
from gymnasium import spaces
from stable_baselines3 import DQN

from src.agents.discrete_actions import generate_discrete_allocations
from src.agents.dqn import (
    create_dqn,
    evaluate_dqn,
    load_dqn,
    make_dqn_vec_env,
    overlay_dqn_smoke_config,
    rollout_dqn,
    train_dqn,
)
from src.agents.ppo_data import generate_train_eval_returns
from src.environment.discrete_portfolio_env import DiscretePortfolioEnv
from src.environment.portfolio_env import PortfolioEnv
from src.utils.config import get_project_root, load_config


class TestDiscreteAllocations:
    def test_every_row_sums_to_one(self):
        table = generate_discrete_allocations(8, granularity=0.25, max_actions=None)
        np.testing.assert_allclose(table.sum(axis=1), 1.0, atol=1e-10)

    def test_no_negative_weights(self):
        table = generate_discrete_allocations(8, granularity=0.25, max_position_size=1.0)
        assert np.all(table >= -1e-12)

    def test_max_position_constraint(self):
        table = generate_discrete_allocations(
            3, granularity=0.5, max_position_size=0.5, include_equal_weight=False
        )
        assert np.all(table <= 0.5 + 1e-10)
        # (1, 0, 0) is infeasible under a 0.5 cap
        assert not np.any(np.isclose(table[:, 0], 1.0) & np.isclose(table[:, 1], 0.0))

    def test_index_mapping_stable(self):
        a = generate_discrete_allocations(8, granularity=0.25, max_actions=64)
        b = generate_discrete_allocations(8, granularity=0.25, max_actions=64)
        np.testing.assert_array_equal(a, b)
        np.testing.assert_allclose(a[0], np.full(8, 0.125))

    def test_max_actions_cap(self):
        table = generate_discrete_allocations(8, granularity=0.25, max_actions=16)
        assert len(table) <= 16
        assert len(table) >= 1

    def test_unconstrained_count_8x025(self):
        table = generate_discrete_allocations(
            8, granularity=0.25, max_actions=None, include_equal_weight=False
        )
        assert len(table) == 330

    def test_n3_granularity_half(self):
        table = generate_discrete_allocations(
            3, granularity=0.5, include_equal_weight=False, max_actions=None
        )
        assert len(table) == 6
        np.testing.assert_allclose(table.sum(axis=1), 1.0)


class TestDiscreteWrapper:
    def test_wrapper_maps_index_to_weights(self):
        returns = np.random.default_rng(0).normal(0, 0.01, (40, 4))
        env = PortfolioEnv(returns, lookback_window=5)
        table = generate_discrete_allocations(4, granularity=0.5, max_actions=None)
        wrapped = DiscretePortfolioEnv(env, table)
        assert isinstance(wrapped.action_space, spaces.Discrete)
        assert wrapped.action_space.n == len(table)
        np.testing.assert_allclose(wrapped.action_to_weights(0), table[0])

    def test_finite_obs_and_rewards(self):
        returns = np.random.default_rng(1).normal(0, 0.01, (50, 8))
        env = PortfolioEnv(returns, lookback_window=5)
        table = generate_discrete_allocations(8, granularity=0.25, max_actions=12)
        wrapped = DiscretePortfolioEnv(env, table)
        obs, _ = wrapped.reset(seed=0)
        assert np.isfinite(obs).all()
        while True:
            action = wrapped.action_space.sample()
            obs, reward, terminated, truncated, _ = wrapped.step(action)
            assert np.isfinite(obs).all()
            assert np.isfinite(reward)
            if terminated or truncated:
                break

    def test_does_not_change_inner_action_space(self):
        returns = np.random.default_rng(0).normal(0, 0.01, (30, 8))
        inner = PortfolioEnv(returns, lookback_window=5)
        table = generate_discrete_allocations(8, granularity=0.5, max_actions=20)
        wrapped = DiscretePortfolioEnv(inner, table)
        assert isinstance(inner.action_space, spaces.Box)
        assert isinstance(wrapped.action_space, spaces.Discrete)


def _tiny_dqn_config():
    cfg = overlay_dqn_smoke_config(load_config(get_project_root() / "configs" / "default.yaml"))
    cfg["dqn"]["total_timesteps"] = 256
    cfg["dqn"]["buffer_size"] = 1000
    cfg["dqn"]["learning_starts"] = 64
    cfg["dqn"]["batch_size"] = 32
    cfg["dqn"]["train_freq"] = 4
    cfg["dqn"]["gradient_steps"] = 1
    cfg["dqn"]["target_update_interval"] = 64
    cfg["dqn"]["n_envs"] = 1
    cfg["dqn"]["action_space"]["max_actions"] = 12
    cfg["environment"]["lookback_window"] = 5
    return cfg


@pytest.fixture(scope="module")
def tiny_data():
    cfg = _tiny_dqn_config()
    train, eval_path = generate_train_eval_returns(
        cfg,
        n_train=2,
        train_length=80,
        train_seed=21,
        eval_seed=22,
        eval_length=80,
    )
    table = generate_discrete_allocations(8, granularity=0.25, max_actions=12)
    return cfg, train, eval_path, table


class TestDQNConfig:
    def test_config_loads_dqn_section(self):
        cfg = load_config(get_project_root() / "configs" / "default.yaml")
        assert "dqn" in cfg
        required = [
            "learning_rate",
            "buffer_size",
            "learning_starts",
            "batch_size",
            "gamma",
            "train_freq",
            "target_update_interval",
            "exploration_fraction",
            "exploration_initial_eps",
            "exploration_final_eps",
            "action_space",
            "seeds",
        ]
        for key in required:
            assert key in cfg["dqn"]
        assert cfg["dqn"]["eval"]["seed"] != cfg["dqn"]["train"]["seed"]
        assert cfg["dqn"]["eval"]["seed"] == cfg["ppo"]["eval"]["seed"]


class TestDQNModel:
    def test_model_creation(self, tiny_data):
        cfg, train, _, table = tiny_data
        vec = make_dqn_vec_env(train, cfg, table, n_envs=1, seed=0)
        model = create_dqn(vec, cfg, seed=0)
        assert isinstance(model, DQN)
        vec.close()


@pytest.fixture(scope="module")
def trained_dqn(tiny_data, tmp_path_factory):
    cfg, train, eval_path, table = tiny_data
    result = train_dqn(
        train,
        cfg,
        seed=0,
        total_timesteps=256,
        output_dir=tmp_path_factory.mktemp("dqn_run"),
        action_table=table,
    )
    return cfg, eval_path, table, result


class TestDQNTrainEval:
    def test_short_train_save_load(self, trained_dqn):
        cfg, eval_path, table, result = trained_dqn
        assert Path(result["checkpoint_path"]).exists()
        assert Path(result["action_table_path"]).exists()
        loaded, loaded_table = load_dqn(result["checkpoint_path"])
        np.testing.assert_allclose(loaded_table, table)

        bt = evaluate_dqn(loaded, loaded_table, eval_path, cfg, deterministic=True)
        assert np.isfinite(bt.returns).all()
        assert np.isfinite(bt.values).all()
        assert bt.metrics["final_value"] > 0

        roll = rollout_dqn(loaded, loaded_table, eval_path, cfg, seed=3, deterministic=True)
        assert np.isfinite(roll["rewards"]).all()

    def test_deterministic_evaluation(self, trained_dqn):
        cfg, eval_path, table, result = trained_dqn
        model, loaded_table = load_dqn(result["checkpoint_path"])
        a = evaluate_dqn(model, loaded_table, eval_path, cfg, deterministic=True)
        b = evaluate_dqn(model, loaded_table, eval_path, cfg, deterministic=True)
        np.testing.assert_allclose(a.returns, b.returns)
        np.testing.assert_allclose(a.values, b.values)
