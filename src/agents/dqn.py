"""DQN portfolio agent using a discrete allocation table + Stable-Baselines3.

DQN cannot output arbitrary continuous weights. Each action index maps to a
predefined simplex vector; PortfolioEnv still performs accounting.
"""

from __future__ import annotations

from copy import deepcopy
from pathlib import Path
from typing import Any

import numpy as np
from stable_baselines3 import DQN
from stable_baselines3.common.monitor import Monitor
from stable_baselines3.common.vec_env import DummyVecEnv

from src.agents.discrete_actions import allocations_from_config
from src.agents.ppo import (
    EpisodeRewardCallback,
    make_env,
    save_run_metadata,
)
from src.environment.discrete_portfolio_env import DiscretePortfolioEnv
from src.environment.portfolio_env import build_observation
from src.evaluation.backtest import BacktestResult, BacktestState, backtest_config_from_app_config, run_backtest
from src.risk.config import resolve_risk_env_kwargs
from src.utils.reproducibility import set_seed


def overlay_dqn_smoke_config(config: dict[str, Any]) -> dict[str, Any]:
    """Apply smoke-test DQN hyperparameters."""
    cfg = deepcopy(config)
    smoke = cfg["dqn"]["smoke"]
    for key in (
        "total_timesteps",
        "buffer_size",
        "learning_starts",
        "batch_size",
        "train_freq",
        "gradient_steps",
        "target_update_interval",
        "exploration_fraction",
        "n_envs",
    ):
        if key in smoke:
            cfg["dqn"][key] = smoke[key]
    if "max_actions" in smoke:
        cfg["dqn"].setdefault("action_space", {})
        cfg["dqn"]["action_space"]["max_actions"] = smoke["max_actions"]
    return cfg


def make_dqn_env(
    returns_data: np.ndarray,
    config: dict[str, Any],
    action_table: np.ndarray,
    *,
    seed: int | None = None,
    returns_pool: np.ndarray | None = None,
    monitor: bool = False,
    regime_features: np.ndarray | None = None,
    regime_features_pool: np.ndarray | None = None,
) -> DiscretePortfolioEnv | Monitor:
    """PortfolioEnv wrapped with a discrete action table."""
    env = make_env(
        returns_data,
        config,
        seed=seed,
        returns_pool=returns_pool,
        monitor=False,
        regime_features=regime_features,
        regime_features_pool=regime_features_pool,
    )
    wrapped = DiscretePortfolioEnv(env, action_table)
    if monitor:
        return Monitor(wrapped)
    return wrapped


def make_dqn_vec_env(
    trajectories: np.ndarray,
    config: dict[str, Any],
    action_table: np.ndarray,
    *,
    n_envs: int = 1,
    seed: int = 42,
    regime_features_pool: np.ndarray | None = None,
) -> DummyVecEnv:
    """Vectorized discrete-action env sampling training trajectories on reset."""
    if trajectories.ndim != 3:
        raise ValueError("trajectories must have shape (n_traj, T, n_assets)")

    def _factory(rank: int):
        def _init():
            return make_dqn_env(
                trajectories[0],
                config,
                action_table,
                seed=seed + rank,
                returns_pool=trajectories,
                monitor=True,
                regime_features_pool=regime_features_pool,
            )

        return _init

    return DummyVecEnv([_factory(i) for i in range(n_envs)])


def create_dqn(
    env: DummyVecEnv,
    config: dict[str, Any],
    *,
    seed: int = 42,
    tensorboard_log: str | None = None,
) -> DQN:
    """Instantiate SB3 DQN from config."""
    dqn_cfg = config["dqn"]
    net_arch = dqn_cfg.get("net_arch", [64, 64])
    return DQN(
        "MlpPolicy",
        env,
        learning_rate=dqn_cfg["learning_rate"],
        buffer_size=int(dqn_cfg["buffer_size"]),
        learning_starts=int(dqn_cfg["learning_starts"]),
        batch_size=int(dqn_cfg["batch_size"]),
        gamma=float(dqn_cfg["gamma"]),
        train_freq=int(dqn_cfg["train_freq"]),
        gradient_steps=int(dqn_cfg["gradient_steps"]),
        target_update_interval=int(dqn_cfg["target_update_interval"]),
        exploration_fraction=float(dqn_cfg["exploration_fraction"]),
        exploration_initial_eps=float(dqn_cfg["exploration_initial_eps"]),
        exploration_final_eps=float(dqn_cfg["exploration_final_eps"]),
        policy_kwargs={"net_arch": list(net_arch)},
        verbose=dqn_cfg.get("verbose", 0),
        seed=seed,
        tensorboard_log=tensorboard_log,
    )


def train_dqn(
    trajectories: np.ndarray,
    config: dict[str, Any],
    *,
    seed: int = 42,
    total_timesteps: int | None = None,
    output_dir: str | Path | None = None,
    action_table: np.ndarray | None = None,
) -> dict[str, Any]:
    """Train DQN and save model + action table."""
    set_seed(seed)
    dqn_cfg = config["dqn"]
    n_envs = int(dqn_cfg.get("n_envs", 1))
    timesteps = int(total_timesteps or dqn_cfg["total_timesteps"])
    table = (
        action_table
        if action_table is not None
        else allocations_from_config(config, trajectories.shape[-1])
    )

    output_dir = (
        Path(output_dir)
        if output_dir is not None
        else Path(dqn_cfg["checkpoint_path"]) / f"seed_{seed}"
    )
    output_dir.mkdir(parents=True, exist_ok=True)

    from src.regime.config import is_regime_enabled
    from src.regime.observe import encode_pool, fit_hmm_on_returns_pool

    regime_pool = None
    hmm = None
    if is_regime_enabled(config):
        hmm = fit_hmm_on_returns_pool(trajectories, config)
        regime_pool = encode_pool(trajectories, hmm, config)

    vec_env = make_dqn_vec_env(
        trajectories,
        config,
        table,
        n_envs=n_envs,
        seed=seed,
        regime_features_pool=regime_pool,
    )
    tb_log = str(output_dir / "tb") if dqn_cfg.get("tensorboard", False) else None
    model = create_dqn(vec_env, config, seed=seed, tensorboard_log=tb_log)
    callback = EpisodeRewardCallback()
    model.learn(total_timesteps=timesteps, callback=callback, progress_bar=False)

    checkpoint = output_dir / "dqn_model"
    model.save(str(checkpoint))
    np.save(output_dir / "action_table.npy", table)
    rewards = np.array(callback.episode_rewards, dtype=np.float64)
    np.save(output_dir / "episode_rewards.npy", rewards)
    save_run_metadata(
        output_dir,
        config,
        seed,
        extra={
            "algorithm": "dqn",
            "total_timesteps": timesteps,
            "n_actions": int(table.shape[0]),
            "n_train_trajectories": int(trajectories.shape[0]),
            "trajectory_length": int(trajectories.shape[1]),
        },
    )
    vec_env.close()
    if hmm is not None:
        import pickle

        with open(output_dir / "hmm_model.pkl", "wb") as f:
            pickle.dump(hmm, f)
    return {
        "model": model,
        "checkpoint_path": str(checkpoint) + ".zip",
        "action_table_path": str(output_dir / "action_table.npy"),
        "action_table": table,
        "output_dir": output_dir,
        "episode_rewards": rewards,
        "total_timesteps": timesteps,
        "seed": seed,
        "n_actions": int(table.shape[0]),
        "hmm": hmm,
    }


def load_dqn(
    checkpoint_path: str | Path,
    action_table_path: str | Path | None = None,
) -> tuple[DQN, np.ndarray]:
    """Load DQN model and its discrete action table."""
    path = Path(checkpoint_path)
    if path.suffix != ".zip" and not path.exists():
        path = Path(str(path) + ".zip")
    table_path = (
        Path(action_table_path)
        if action_table_path is not None
        else path.parent / "action_table.npy"
    )
    if not table_path.exists():
        raise FileNotFoundError(
            f"DQN action table not found at {table_path}. "
            "Train with train_dqn so action_table.npy is saved beside the model."
        )
    model = DQN.load(str(path))
    table = np.load(table_path)
    return model, table


class DQNWeightPolicy:
    """Backtest policy: DQN index → predefined allocation vector."""

    def __init__(
        self,
        model: DQN,
        action_table: np.ndarray,
        *,
        lookback_window: int,
        deterministic: bool = True,
        regime_features: np.ndarray | None = None,
    ) -> None:
        self.model = model
        self.action_table = np.asarray(action_table, dtype=np.float64)
        self.lookback_window = lookback_window
        self.deterministic = deterministic
        self.regime_features = (
            None if regime_features is None else np.asarray(regime_features, dtype=np.float64)
        )

    def __call__(self, state: BacktestState, drifted_weights: np.ndarray) -> np.ndarray:
        regime_vec = None
        if self.regime_features is not None:
            t = min(max(state.step, 0), len(self.regime_features) - 1)
            regime_vec = self.regime_features[t]
        obs = build_observation(
            state.returns_data,
            state.step,
            self.lookback_window,
            state.weights,
            regime_vec=regime_vec,
        )
        action, _ = self.model.predict(obs, deterministic=self.deterministic)
        idx = int(np.asarray(action).item())
        return self.action_table[idx].copy()


def evaluate_dqn(
    model: DQN,
    action_table: np.ndarray,
    returns_data: np.ndarray,
    config: dict[str, Any],
    *,
    deterministic: bool = True,
    strategy_name: str = "dqn",
    hmm: Any = None,
    regime_features: np.ndarray | None = None,
) -> BacktestResult:
    """Evaluate DQN through the shared backtest engine."""
    from src.regime.config import is_regime_enabled
    from src.regime.observe import encode_returns

    env_kwargs = resolve_risk_env_kwargs(config)
    max_position = float(env_kwargs["max_position_size"])
    table = np.asarray(action_table, dtype=np.float64)
    if np.any(table > max_position + 1e-8):
        raise ValueError(
            "DQN action table contains weights above max_position; "
            "regenerate the table under the same position constraint."
        )
    if not np.allclose(table.sum(axis=1), 1.0, atol=1e-8):
        raise ValueError("Every DQN allocation must sum to 1")
    if is_regime_enabled(config) and regime_features is None:
        if hmm is None:
            raise ValueError("Regime-aware evaluation requires hmm or regime_features")
        regime_features = encode_returns(returns_data, hmm, config)[0]
    bt_config = backtest_config_from_app_config(config)
    policy = DQNWeightPolicy(
        model,
        table,
        lookback_window=env_kwargs["lookback_window"],
        deterministic=deterministic,
        regime_features=regime_features,
    )
    return run_backtest(
        returns_data,
        policy,
        strategy_name=strategy_name,
        config=bt_config,
    )


def rollout_dqn(
    model: DQN,
    action_table: np.ndarray,
    returns_data: np.ndarray,
    config: dict[str, Any],
    *,
    seed: int | None = None,
    deterministic: bool = True,
    hmm: Any = None,
    regime_features: np.ndarray | None = None,
) -> dict[str, Any]:
    """Roll out DQN inside the discrete wrapper around PortfolioEnv."""
    from src.evaluation.metrics import compute_all_metrics
    from src.regime.config import is_regime_enabled
    from src.regime.observe import encode_returns

    if is_regime_enabled(config) and regime_features is None:
        if hmm is None:
            raise ValueError("Regime-aware DQN rollout requires hmm or regime_features")
        regime_features = encode_returns(returns_data, hmm, config)[0]
    env = make_dqn_env(
        returns_data,
        config,
        action_table,
        seed=seed,
        regime_features=regime_features,
    )
    obs, _ = env.reset(seed=seed)
    rewards: list[float] = []
    terminated = truncated = False
    while not (terminated or truncated):
        action, _ = model.predict(obs, deterministic=deterministic)
        obs, reward, terminated, truncated, _ = env.step(action)
        rewards.append(float(reward))
        if not np.isfinite(reward):
            raise ValueError("Non-finite reward during DQN rollout")
    inner = env.unwrapped
    net_returns = np.array(inner.net_return_history, dtype=np.float64)
    turnovers = np.array(inner.turnover_history, dtype=np.float64)
    txn = np.array(inner.txn_cost_history, dtype=np.float64)
    eval_cfg = config["evaluation"]
    metrics = compute_all_metrics(
        net_returns,
        turnovers,
        risk_free_rate=eval_cfg["risk_free_rate"],
        trading_days_per_year=eval_cfg["trading_days_per_year"],
        confidence_level=eval_cfg.get("confidence_level", 0.95),
        transaction_costs=txn,
        final_value=inner.portfolio_value,
    )
    return {
        "metrics": metrics,
        "rewards": np.array(rewards, dtype=np.float64),
        "returns": net_returns,
        "turnovers": turnovers,
        "transaction_costs": txn,
        "values": np.array(inner.value_history, dtype=np.float64),
        "weights": inner.weight_history,
        "final_value": inner.portfolio_value,
    }
