"""Gymnasium wrapper: discrete action index → continuous portfolio weights.

Does not change PortfolioEnv. DQN selects an index; this wrapper maps it to a
predefined allocation and forwards that vector to the continuous environment.
"""

from __future__ import annotations

from typing import Any, SupportsInt

import gymnasium as gym
import numpy as np
from gymnasium import spaces

from src.environment.portfolio_env import PortfolioEnv


def _as_index(action: SupportsInt | np.ndarray) -> int:
    if isinstance(action, np.ndarray):
        return int(action.item())
    return int(action)


class DiscretePortfolioEnv(gym.Wrapper):
    """Map Discrete(n_actions) onto PortfolioEnv's continuous weight vector."""

    def __init__(self, env: PortfolioEnv, action_table: np.ndarray) -> None:
        super().__init__(env)
        table = np.asarray(action_table, dtype=np.float64)
        if table.ndim != 2:
            raise ValueError("action_table must have shape (n_actions, n_assets)")
        if table.shape[1] != env.n_assets:
            raise ValueError(
                f"action_table n_assets {table.shape[1]} != env.n_assets {env.n_assets}"
            )
        if not np.allclose(table.sum(axis=1), 1.0, atol=1e-8):
            raise ValueError("Every discrete allocation must sum to 1")
        if np.any(table < -1e-12):
            raise ValueError("Discrete allocations must be non-negative")
        if np.any(table > env.max_position_size + 1e-8):
            raise ValueError(
                "Discrete action table contains weights above env.max_position_size; "
                "regenerate the table under the same position constraint."
            )
        self.action_table = table
        self.n_actions = table.shape[0]
        self.action_space = spaces.Discrete(self.n_actions)

    def action_to_weights(self, action: SupportsInt | np.ndarray) -> np.ndarray:
        idx = _as_index(action)
        if idx < 0 or idx >= self.n_actions:
            raise IndexError(f"Action index {idx} outside [0, {self.n_actions})")
        return self.action_table[idx].copy()

    def step(self, action: SupportsInt | np.ndarray) -> tuple[Any, float, bool, bool, dict]:
        weights = self.action_to_weights(action)
        return self.env.step(weights)
