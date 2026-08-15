"""SAC portfolio agent using Stable-Baselines3.

Uses the same PortfolioEnv, observation, action simplex, and economic
net-return accounting as PPO. Optional Phase 8 risk penalties reshape
the training reward when enabled in config; they do not change wealth.
"""

from __future__ import annotations

from copy import deepcopy
from pathlib import Path
from typing import Any

import numpy as np
from stable_baselines3 import SAC
from stable_baselines3.common.vec_env import DummyVecEnv

from src.agents.ppo import (
    EpisodeRewardCallback,
    env_kwargs_from_config,
    make_env,
    make_vec_env,
    rollout_env,
    save_run_metadata,
)
from src.environment.accounting import normalize_weights
from src.environment.portfolio_env import build_observation
from src.evaluation.backtest import BacktestResult, BacktestState, backtest_config_from_app_config, run_backtest
from src.regime.config import is_regime_enabled
from src.regime.observe import encode_returns
from src.utils.reproducibility import set_seed


def overlay_sac_smoke_config(config: dict[str, Any]) -> dict[str, Any]:
    """Return a copy of config with smoke-test SAC hyperparameters applied."""
    cfg = deepcopy(config)
    smoke = cfg["sac"]["smoke"]
    for key in (
        "total_timesteps",
        "buffer_size",
        "learning_starts",
        "batch_size",
        "train_freq",
        "gradient_steps",
        "n_envs",
    ):
        if key in smoke:
            cfg["sac"][key] = smoke[key]
    return cfg


def _ent_coef(value: Any) -> str | float:
    if isinstance(value, str):
        return value
    return float(value)


def create_sac(
    env: DummyVecEnv,
    config: dict[str, Any],
    *,
    seed: int = 42,
    tensorboard_log: str | None = None,
) -> SAC:
    """Instantiate SAC with hyperparameters from config."""
    sac_cfg = config["sac"]
    net_arch = sac_cfg.get("net_arch", [64, 64])
    return SAC(
        "MlpPolicy",
        env,
        learning_rate=sac_cfg["learning_rate"],
        buffer_size=int(sac_cfg["buffer_size"]),
        learning_starts=int(sac_cfg["learning_starts"]),
        batch_size=int(sac_cfg["batch_size"]),
        tau=float(sac_cfg["tau"]),
        gamma=float(sac_cfg["gamma"]),
        train_freq=int(sac_cfg["train_freq"]),
        gradient_steps=int(sac_cfg["gradient_steps"]),
        ent_coef=_ent_coef(sac_cfg.get("ent_coef", "auto")),
        policy_kwargs={"net_arch": list(net_arch)},
        verbose=sac_cfg.get("verbose", 0),
        seed=seed,
        tensorboard_log=tensorboard_log,
    )


def train_sac(
    trajectories: np.ndarray,
    config: dict[str, Any],
    *,
    seed: int = 42,
    total_timesteps: int | None = None,
    output_dir: str | Path | None = None,
) -> dict[str, Any]:
    """Train SAC on return trajectories and save artifacts."""
    set_seed(seed)
    sac_cfg = config["sac"]
    n_envs = int(sac_cfg.get("n_envs", 1))
    timesteps = int(total_timesteps or sac_cfg["total_timesteps"])

    output_dir = (
        Path(output_dir)
        if output_dir is not None
        else Path(sac_cfg["checkpoint_path"]) / f"seed_{seed}"
    )
    output_dir.mkdir(parents=True, exist_ok=True)

    from src.regime.config import is_regime_enabled
    from src.regime.observe import encode_pool, fit_hmm_on_returns_pool

    regime_pool = None
    hmm = None
    if is_regime_enabled(config):
        hmm = fit_hmm_on_returns_pool(trajectories, config)
        regime_pool = encode_pool(trajectories, hmm, config)

    vec_env = make_vec_env(
        trajectories,
        config,
        n_envs=n_envs,
        seed=seed,
        regime_features_pool=regime_pool,
    )
    tb_log = str(output_dir / "tb") if sac_cfg.get("tensorboard", False) else None
    model = create_sac(vec_env, config, seed=seed, tensorboard_log=tb_log)
    callback = EpisodeRewardCallback()
    model.learn(total_timesteps=timesteps, callback=callback, progress_bar=False)

    checkpoint = output_dir / "sac_model"
    model.save(str(checkpoint))
    rewards = np.array(callback.episode_rewards, dtype=np.float64)
    np.save(output_dir / "episode_rewards.npy", rewards)
    save_run_metadata(
        output_dir,
        config,
        seed,
        extra={
            "algorithm": "sac",
            "total_timesteps": timesteps,
            "n_train_trajectories": int(trajectories.shape[0]),
            "trajectory_length": int(trajectories.shape[1]),
            "n_episode_rewards": int(len(rewards)),
            "risk_aware": bool(config.get("risk_aware", False)),
            "env_kwargs": env_kwargs_from_config(config),
        },
    )
    if hmm is not None:
        import pickle

        with open(output_dir / "hmm_model.pkl", "wb") as f:
            pickle.dump(hmm, f)
    vec_env.close()
    return {
        "model": model,
        "checkpoint_path": str(checkpoint) + ".zip",
        "output_dir": output_dir,
        "episode_rewards": rewards,
        "total_timesteps": timesteps,
        "seed": seed,
        "hmm": hmm,
    }


def load_sac(checkpoint_path: str | Path) -> SAC:
    """Load a saved SAC model."""
    path = Path(checkpoint_path)
    if path.suffix != ".zip" and not path.exists():
        path = Path(str(path) + ".zip")
    return SAC.load(str(path))


class SACWeightPolicy:
    """Backtest weight policy using a trained SAC model.

    Observation is identical to PPO/PortfolioEnv: returns in [t-L, t) plus
    current weights. ``returns[t]`` is never observed. Drifted weights are
    ignored so this period's return cannot leak through drift.
    """

    def __init__(
        self,
        model: SAC,
        *,
        lookback_window: int,
        max_position_size: float = 1.0,
        deterministic: bool = True,
        regime_features: np.ndarray | None = None,
    ) -> None:
        self.model = model
        self.lookback_window = lookback_window
        self.max_position_size = max_position_size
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
        return normalize_weights(np.asarray(action, dtype=np.float64), self.max_position_size)


def evaluate_sac(
    model: SAC,
    returns_data: np.ndarray,
    config: dict[str, Any],
    *,
    deterministic: bool = True,
    strategy_name: str = "sac",
    hmm: Any = None,
    regime_features: np.ndarray | None = None,
) -> BacktestResult:
    """Evaluate SAC on a return path using the shared backtest engine."""
    env_kwargs = env_kwargs_from_config(config)
    bt_config = backtest_config_from_app_config(config)
    if is_regime_enabled(config) and regime_features is None:
        if hmm is None:
            raise ValueError("Regime-aware evaluation requires hmm or regime_features")
        regime_features = encode_returns(returns_data, hmm, config)[0]
    policy = SACWeightPolicy(
        model,
        lookback_window=env_kwargs["lookback_window"],
        max_position_size=env_kwargs["max_position_size"],
        deterministic=deterministic,
        regime_features=regime_features,
    )
    return run_backtest(
        returns_data,
        policy,
        strategy_name=strategy_name,
        config=bt_config,
    )


def rollout_sac(
    model: SAC,
    returns_data: np.ndarray,
    config: dict[str, Any],
    *,
    seed: int | None = None,
    deterministic: bool = True,
    hmm: Any = None,
    regime_features: np.ndarray | None = None,
) -> dict[str, Any]:
    """Roll out SAC inside PortfolioEnv (same helper as PPO)."""
    return rollout_env(
        model,
        returns_data,
        config,
        seed=seed,
        deterministic=deterministic,
        hmm=hmm,
        regime_features=regime_features,
    )
