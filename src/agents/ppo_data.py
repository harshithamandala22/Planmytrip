"""Helpers for PPO experiment scripts."""

from __future__ import annotations

from copy import deepcopy
from typing import Any

import numpy as np

from src.data.gbm import GBMParameters, generate_trajectories, generate_trajectory


def overlay_ppo_smoke_config(config: dict[str, Any]) -> dict[str, Any]:
    """Return a copy of config with smoke-test PPO hyperparameters applied."""
    cfg = deepcopy(config)
    smoke = cfg["ppo"]["smoke"]
    cfg["ppo"]["total_timesteps"] = smoke["total_timesteps"]
    cfg["ppo"]["n_steps"] = smoke["n_steps"]
    cfg["ppo"]["batch_size"] = smoke["batch_size"]
    cfg["ppo"]["n_epochs"] = smoke["n_epochs"]
    cfg["ppo"]["n_envs"] = smoke["n_envs"]
    return cfg


def generate_train_eval_returns(
    config: dict[str, Any],
    *,
    n_train: int,
    train_length: int,
    train_seed: int,
    eval_seed: int,
    eval_length: int,
) -> tuple[np.ndarray, np.ndarray]:
    """Generate separate train and eval GBM paths with different seeds."""
    if train_seed == eval_seed:
        raise ValueError("Train and eval seeds must differ to avoid path leakage")
    params = GBMParameters.from_config(config)
    train_rng = np.random.default_rng(train_seed)
    eval_rng = np.random.default_rng(eval_seed)
    train = generate_trajectories(
        params.expected_returns,
        params.volatilities,
        n_trajectories=n_train,
        trajectory_length=train_length,
        dt=params.dt,
        rng=train_rng,
        chunk_size=None,
        chol=params.cholesky_factor,
    )
    eval_path = generate_trajectory(
        params.expected_returns,
        params.volatilities,
        eval_length,
        params.dt,
        eval_rng,
        chol=params.cholesky_factor,
    )
    return train, eval_path
