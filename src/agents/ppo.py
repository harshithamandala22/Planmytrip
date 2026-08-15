"""PPO portfolio agent using Stable-Baselines3.

The policy outputs continuous long-only allocations. PortfolioEnv clips,
caps, and normalizes them so weights sum to 1. Default reward is net
portfolio return after economic trading costs. Optional Phase 8 risk
penalties (turnover / drawdown / CVaR) reshape the reward without
changing wealth; enable them via ``risk_aware`` / ``risk.*`` in config.
"""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import numpy as np
import yaml
from stable_baselines3 import PPO
from stable_baselines3.common.callbacks import BaseCallback
from stable_baselines3.common.monitor import Monitor
from stable_baselines3.common.vec_env import DummyVecEnv

from src.environment.accounting import normalize_weights
from src.environment.portfolio_env import PortfolioEnv, build_observation
from src.evaluation.backtest import (
    BacktestResult,
    BacktestState,
    backtest_config_from_app_config,
    run_backtest,
)
from src.evaluation.metrics import compute_all_metrics
from src.regime.config import is_regime_enabled
from src.regime.observe import encode_pool, encode_returns, fit_hmm_on_returns_pool
from src.risk.config import is_risk_aware, resolve_risk_env_kwargs
from src.utils.reproducibility import set_seed


def env_kwargs_from_config(config: dict[str, Any]) -> dict[str, Any]:
    """Extract PortfolioEnv constructor kwargs from config (excluding returns)."""
    return resolve_risk_env_kwargs(config)


def _regime_env_kwargs(
    config: dict[str, Any],
    *,
    regime_features: np.ndarray | None = None,
    regime_features_pool: np.ndarray | None = None,
) -> dict[str, Any]:
    regime = config.get("regime") or {}
    enabled = bool(regime.get("enabled", False))
    return {
        "regime_enabled": enabled,
        "n_regimes": int(regime.get("n_regimes", 3)),
        "regime_encoding": str(regime.get("encoding", "onehot")),
        "regime_features": regime_features,
        "regime_features_pool": regime_features_pool,
    }


def make_env(
    returns_data: np.ndarray,
    config: dict[str, Any],
    *,
    seed: int | None = None,
    returns_pool: np.ndarray | None = None,
    monitor: bool = False,
    regime_features: np.ndarray | None = None,
    regime_features_pool: np.ndarray | None = None,
) -> PortfolioEnv | Monitor:
    """Create a PortfolioEnv from config."""
    env = PortfolioEnv(
        returns_data,
        seed=seed,
        returns_pool=returns_pool,
        **env_kwargs_from_config(config),
        **_regime_env_kwargs(
            config,
            regime_features=regime_features,
            regime_features_pool=regime_features_pool,
        ),
    )
    if monitor:
        return Monitor(env)
    return env


def make_vec_env(
    trajectories: np.ndarray,
    config: dict[str, Any],
    *,
    n_envs: int = 1,
    seed: int = 42,
    regime_features_pool: np.ndarray | None = None,
) -> DummyVecEnv:
    """Vectorized env that samples a training trajectory on each reset."""
    if trajectories.ndim != 3:
        raise ValueError("trajectories must have shape (n_traj, T, n_assets)")

    def _factory(rank: int):
        def _init():
            env = make_env(
                trajectories[0],
                config,
                seed=seed + rank,
                returns_pool=trajectories,
                monitor=True,
                regime_features_pool=regime_features_pool,
            )
            return env

        return _init

    return DummyVecEnv([_factory(i) for i in range(n_envs)])


class EpisodeRewardCallback(BaseCallback):
    """Record episode rewards from Monitor wrappers."""

    def __init__(self) -> None:
        super().__init__()
        self.episode_rewards: list[float] = []

    def _on_step(self) -> bool:
        for info in self.locals.get("infos", []):
            episode = info.get("episode")
            if episode is not None:
                self.episode_rewards.append(float(episode["r"]))
        return True


def create_ppo(
    env: DummyVecEnv,
    config: dict[str, Any],
    *,
    seed: int = 42,
    tensorboard_log: str | None = None,
) -> PPO:
    """Instantiate PPO with hyperparameters from config."""
    ppo_cfg = config["ppo"]
    net_arch = ppo_cfg.get("net_arch", [64, 64])
    return PPO(
        "MlpPolicy",
        env,
        learning_rate=ppo_cfg["learning_rate"],
        n_steps=ppo_cfg["n_steps"],
        batch_size=ppo_cfg["batch_size"],
        n_epochs=ppo_cfg["n_epochs"],
        gamma=ppo_cfg["gamma"],
        gae_lambda=ppo_cfg["gae_lambda"],
        clip_range=ppo_cfg["clip_range"],
        ent_coef=ppo_cfg["ent_coef"],
        vf_coef=ppo_cfg.get("vf_coef", 0.5),
        max_grad_norm=ppo_cfg.get("max_grad_norm", 0.5),
        policy_kwargs={"net_arch": list(net_arch)},
        verbose=ppo_cfg.get("verbose", 0),
        seed=seed,
        tensorboard_log=tensorboard_log,
    )


def save_run_metadata(
    output_dir: Path,
    config: dict[str, Any],
    seed: int,
    extra: dict[str, Any] | None = None,
) -> None:
    """Save the config and seed used for a training run."""
    output_dir.mkdir(parents=True, exist_ok=True)
    payload = {"seed": seed, "config": config}
    if extra:
        payload["extra"] = extra
    with open(output_dir / "run_config.yaml", "w", encoding="utf-8") as f:
        yaml.safe_dump(config, f, sort_keys=False)
    with open(output_dir / "run_metadata.json", "w", encoding="utf-8") as f:
        json.dump({"seed": seed, **(extra or {})}, f, indent=2, default=str)


def train_ppo(
    trajectories: np.ndarray,
    config: dict[str, Any],
    *,
    seed: int = 42,
    total_timesteps: int | None = None,
    output_dir: str | Path | None = None,
) -> dict[str, Any]:
    """Train PPO on synthetic (or other) return trajectories and save artifacts."""
    set_seed(seed)
    ppo_cfg = config["ppo"]
    n_envs = int(ppo_cfg.get("n_envs", 1))
    timesteps = int(total_timesteps or ppo_cfg["total_timesteps"])

    output_dir = Path(output_dir) if output_dir is not None else Path(ppo_cfg["checkpoint_path"]) / f"seed_{seed}"
    output_dir.mkdir(parents=True, exist_ok=True)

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
    tb_log = str(output_dir / "tb") if ppo_cfg.get("tensorboard", False) else None
    model = create_ppo(vec_env, config, seed=seed, tensorboard_log=tb_log)
    callback = EpisodeRewardCallback()
    model.learn(total_timesteps=timesteps, callback=callback, progress_bar=False)

    checkpoint = output_dir / "ppo_model"
    model.save(str(checkpoint))
    rewards = np.array(callback.episode_rewards, dtype=np.float64)
    np.save(output_dir / "episode_rewards.npy", rewards)
    save_run_metadata(
        output_dir,
        config,
        seed,
        extra={
            "total_timesteps": timesteps,
            "n_train_trajectories": int(trajectories.shape[0]),
            "trajectory_length": int(trajectories.shape[1]),
            "n_episode_rewards": int(len(rewards)),
            "risk_aware": is_risk_aware(config),
            "env_kwargs": env_kwargs_from_config(config),
            "regime_enabled": is_regime_enabled(config),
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


def load_ppo(checkpoint_path: str | Path) -> PPO:
    """Load a saved PPO model."""
    path = Path(checkpoint_path)
    if path.suffix != ".zip" and not path.exists():
        path = Path(str(path) + ".zip")
    return PPO.load(str(path))


class PPOWeightPolicy:
    """Backtest weight policy using a trained PPO model.

    Observation matches PortfolioEnv: past returns in [t-L, t) plus current
    weights. The current period return ``returns[t]`` is never in the
    observation. ``drifted_weights`` are ignored so the policy cannot see
    this period's realized return through drift.
    """

    def __init__(
        self,
        model: PPO,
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


def evaluate_ppo(
    model: PPO,
    returns_data: np.ndarray,
    config: dict[str, Any],
    *,
    deterministic: bool = True,
    strategy_name: str = "ppo",
    hmm: Any = None,
    regime_features: np.ndarray | None = None,
) -> BacktestResult:
    """Evaluate PPO on a return path using the shared backtest engine."""
    env_kwargs = env_kwargs_from_config(config)
    bt_config = backtest_config_from_app_config(config)
    if is_regime_enabled(config) and regime_features is None:
        if hmm is None:
            raise ValueError("Regime-aware evaluation requires hmm or regime_features")
        regime_features = encode_returns(returns_data, hmm, config)[0]
    policy = PPOWeightPolicy(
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


def rollout_env(
    model: PPO,
    returns_data: np.ndarray,
    config: dict[str, Any],
    *,
    seed: int | None = None,
    deterministic: bool = True,
    hmm: Any = None,
    regime_features: np.ndarray | None = None,
) -> dict[str, Any]:
    """Roll out PPO inside PortfolioEnv (training-consistent interaction)."""
    if is_regime_enabled(config) and regime_features is None:
        if hmm is None:
            raise ValueError("Regime-aware rollout requires hmm or regime_features")
        regime_features = encode_returns(returns_data, hmm, config)[0]
    env = make_env(returns_data, config, seed=seed, regime_features=regime_features)
    obs, _ = env.reset(seed=seed)
    rewards: list[float] = []
    terminated = truncated = False
    while not (terminated or truncated):
        action, _ = model.predict(obs, deterministic=deterministic)
        obs, reward, terminated, truncated, _ = env.step(action)
        rewards.append(float(reward))
        if not np.isfinite(reward):
            raise ValueError("Non-finite reward during PPO rollout")
    net_returns = np.array(env.net_return_history, dtype=np.float64)
    turnovers = np.array(env.turnover_history, dtype=np.float64)
    txn = np.array(env.txn_cost_history, dtype=np.float64)
    eval_cfg = config["evaluation"]
    metrics = compute_all_metrics(
        net_returns,
        turnovers,
        risk_free_rate=eval_cfg["risk_free_rate"],
        trading_days_per_year=eval_cfg["trading_days_per_year"],
        confidence_level=eval_cfg.get("confidence_level", 0.95),
        transaction_costs=txn,
        final_value=env.portfolio_value,
    )
    return {
        "metrics": metrics,
        "rewards": np.array(rewards, dtype=np.float64),
        "returns": net_returns,
        "turnovers": turnovers,
        "transaction_costs": txn,
        "values": np.array(env.value_history, dtype=np.float64),
        "weights": env.weight_history,
        "final_value": env.portfolio_value,
    }
