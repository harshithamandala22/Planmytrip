"""Walk-forward RL train/eval. Models see only the current fold's train window.

DQN uses a discrete simplex action table built from configuration/constraints,
never from future returns. PPO and SAC output continuous allocations.
"""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Any

import numpy as np

from src.agents.discrete_actions import allocations_from_config
from src.agents.dqn import DQNWeightPolicy, train_dqn
from src.agents.ppo import PPOWeightPolicy, train_ppo
from src.agents.sac import SACWeightPolicy, train_sac
from src.evaluation.backtest import (
    BacktestConfig,
    BacktestResult,
    BacktestState,
    run_backtest,
)
from src.regime.config import is_regime_enabled
from src.regime.observe import encode_returns, fit_hmm_on_returns
from src.risk.config import resolve_risk_env_kwargs
from src.walk_forward.folds import WalkForwardFold


def training_returns(returns: np.ndarray, fold: WalkForwardFold) -> np.ndarray:
    """Return the train window only. Callers must not pass this through test data."""
    return np.asarray(returns[fold.train_slice], dtype=np.float64)


def test_returns(returns: np.ndarray, fold: WalkForwardFold) -> np.ndarray:
    return np.asarray(returns[fold.test_slice], dtype=np.float64)


def prefix_returns(returns: np.ndarray, fold: WalkForwardFold) -> np.ndarray:
    """All observations with index < test_end (train/val/this fold's test)."""
    return np.asarray(returns[: fold.test_end], dtype=np.float64)


@dataclass
class PrefixedBacktestPolicy:
    """Evaluate on the test window while observing history before test_start.

    ``state.step`` is the index within the test array. Observations are built
    from ``full_returns`` at global index ``test_start + state.step``, so the
    lookback can use train/validation days without scoring those days.
    """

    inner: Any
    full_returns: np.ndarray
    test_start: int

    def __call__(self, state: BacktestState, drifted_weights: np.ndarray) -> np.ndarray:
        global_step = self.test_start + int(state.step)
        remapped = BacktestState(
            step=global_step,
            weights=state.weights,
            portfolio_value=state.portfolio_value,
            returns_data=self.full_returns,
            weight_history=state.weight_history,
            value_history=state.value_history,
        )
        return self.inner(remapped, drifted_weights)


def fit_fold_hmm(
    returns: np.ndarray,
    fold: WalkForwardFold,
    config: dict[str, Any],
    *,
    tickers: list[str] | None = None,
):
    """Fit HMM on train features only. Encode using data up to test_end (causal)."""
    train = training_returns(returns, fold)
    hmm, proxy_train, feats_train = fit_hmm_on_returns(train, config, tickers=tickers)
    prefix = prefix_returns(returns, fold)
    encoding, proxy_prefix, feats_prefix = encode_returns(
        prefix, hmm, config, tickers=tickers
    )
    stats = hmm.statistics(
        hmm.filter(feats_train), proxy_train, volatilities=feats_train[:, 1]
    )
    test_feats = feats_prefix[fold.test_start : fold.test_end]
    test_proxy = proxy_prefix[fold.test_start : fold.test_end]
    test_states = hmm.filter(feats_prefix)[fold.test_start : fold.test_end]
    test_stats = hmm.statistics(
        test_states, test_proxy, volatilities=test_feats[:, 1]
    )
    meta = {
        "n_regimes": hmm.n_regimes,
        "train_regime_stats": stats,
        "test_regime_stats": test_stats,
        "train_frequencies": {int(r["regime"]): r["frequency"] for r in stats},
        "test_frequencies": {int(r["regime"]): r["frequency"] for r in test_stats},
        "note": "Regime labels are latent statistical states, not ground truth.",
    }
    return hmm, encoding, meta, test_states


def train_pool_for_fold(
    returns: np.ndarray,
    fold: WalkForwardFold,
    config: dict[str, Any],
    *,
    tickers: list[str] | None = None,
) -> tuple[np.ndarray, dict[str, Any]]:
    """Build the RL training pool for a fold.

    The clean default is synthetic-only training when a synthetic pool is enabled.
    Historical train-window data is kept only under an explicit opt-in for mixed
    training, preserving backward compatibility for existing Phase 1–10 usages.
    Test-period data is never included in fitting or pool generation.
    """
    train = training_returns(returns, fold)
    syn = (config.get("walk_forward") or {}).get("synthetic") or {}
    enabled = bool(syn.get("enabled", int(syn.get("n_trajectories", 0)) > 0))
    n_extra = int(syn.get("n_trajectories", 0))
    include_historical = bool(syn.get("historical_included", False))
    pool = train[None, ...] if include_historical else np.empty((0, train.shape[0], train.shape[1]), dtype=np.float64)
    generated = 0
    used = 0
    method = "historical_train_window" if include_historical else "synthetic_only"

    if enabled and n_extra > 0:
        from src.data.gbm import (
            fit_regime_aware_simulator,
            generate_regime_aware_trajectories,
        )

        seed = int(syn.get("seed", config.get("seed", 42)))
        rng = np.random.default_rng(seed + 1000 * fold.fold_id)
        sim = fit_regime_aware_simulator(train, config, tickers=tickers, seed=seed + fold.fold_id)
        chunk_size = int(syn.get("chunk_size") or min(256, max(1, n_extra)))
        chunks = generate_regime_aware_trajectories(
            sim,
            n_trajectories=n_extra,
            trajectory_length=int(train.shape[0]),
            rng=rng,
            chunk_size=chunk_size,
        )
        extra = (
            np.concatenate(list(chunks), axis=0)
            if hasattr(chunks, "__iter__") and not isinstance(chunks, np.ndarray)
            else chunks
        )
        generated = int(extra.shape[0])
        cap = syn.get("n_used")
        if cap is not None:
            extra = extra[: int(cap)]
        if include_historical:
            pool = np.concatenate([train[None, ...], extra], axis=0)
            used = int(pool.shape[0])
            method = "historical_train_window + regime_aware_hmm_simulator"
        else:
            pool = extra
            used = int(pool.shape[0])
            method = "regime_aware_hmm_simulator"
    elif n_extra > 0:
        from src.data.gbm import GBMParameters, generate_trajectories

        params = GBMParameters.from_config(config)
        seed = int(syn.get("seed", config.get("seed", 42)))
        rng = np.random.default_rng(seed + 1000 * fold.fold_id)
        extra = generate_trajectories(
            params.expected_returns,
            params.volatilities,
            n_trajectories=n_extra,
            trajectory_length=int(train.shape[0]),
            dt=params.dt,
            rng=rng,
            chunk_size=None,
            chol=params.cholesky_factor,
        )
        generated = int(extra.shape[0])
        cap = syn.get("n_used")
        if cap is not None:
            extra = extra[: int(cap)]
        if include_historical:
            pool = np.concatenate([train[None, ...], extra], axis=0)
            used = int(pool.shape[0])
            method = "historical_train_window + independent_gbm"
        else:
            pool = extra
            used = int(pool.shape[0])
            method = "independent_gbm"
    elif include_historical:
        pool = train[None, ...]
        used = 1
    else:
        pool = train[None, ...]
        used = 1
        method = "historical_train_window"

    if pool.size == 0:
        pool = train[None, ...]
        used = 1
        method = "historical_train_window"

    info = {
        "sampling_method": method,
        "n_generated_trajectories": generated,
        "n_used_trajectories": used,
        "train_length": int(train.shape[0]),
        "n_assets": int(train.shape[1]),
        "random_seed": int(syn.get("seed", config.get("seed", 42))),
        "simulator_type": "regime_aware_hmm_gbm" if method.startswith("regime_aware") or method.startswith("historical_train_window + regime_aware") else "independent_gbm" if method.startswith("independent") or method.startswith("historical_train_window + independent") else "historical_train_window",
        "regime_count": int((config.get("regime") or {}).get("n_regimes", 3)),
        "generation_config": {
            "enabled": enabled,
            "n_trajectories": int(n_extra),
            "n_used": int(syn.get("n_used", 0)) if syn.get("n_used") is not None else None,
            "chunk_size": int(syn.get("chunk_size") or min(256, max(1, n_extra))),
            "train_window_only": True,
            "uses_test_data": False,
            "historical_included": include_historical,
        },
        "regime_parameters": {
            "proxy": str((config.get("regime") or {}).get("proxy", "equal_weight")),
            "vol_window": int((config.get("regime") or {}).get("vol_window", 21)),
            "n_regimes": int((config.get("regime") or {}).get("n_regimes", 3)),
            "encoding": str((config.get("regime") or {}).get("encoding", "onehot")),
        },
        "includes_test_returns": False,
        "pool_design": {
            "mode": "synthetic_only" if (enabled and n_extra > 0 and not include_historical) else "mixed" if include_historical and (generated > 0 or n_extra > 0) else "historical_only",
            "historical_train_included": include_historical,
            "synthetic_train_enabled": enabled,
        },
    }
    return pool, info


def train_rl_on_fold(
    algorithm: str,
    train_pool: np.ndarray,
    config: dict[str, Any],
    *,
    seed: int,
    output_dir: Path,
) -> dict[str, Any]:
    """Train one RL algorithm on the fold training pool only."""
    if train_pool.ndim != 3:
        raise ValueError("train_pool must be (n_traj, T, n_assets)")
    output_dir.mkdir(parents=True, exist_ok=True)
    if algorithm == "ppo":
        return train_ppo(train_pool, config, seed=seed, output_dir=output_dir)
    if algorithm == "sac":
        return train_sac(train_pool, config, seed=seed, output_dir=output_dir)
    if algorithm == "dqn":
        table = allocations_from_config(config, train_pool.shape[-1])
        return train_dqn(
            train_pool, config, seed=seed, output_dir=output_dir, action_table=table
        )
    raise ValueError(f"Unknown RL algorithm {algorithm}")


def _inner_policy(
    algorithm: str,
    train_result: dict[str, Any],
    config: dict[str, Any],
    regime_features: np.ndarray | None,
):
    env_kwargs = resolve_risk_env_kwargs(config)
    lookback = int(env_kwargs["lookback_window"])
    max_pos = float(env_kwargs["max_position_size"])
    model = train_result["model"]
    if algorithm == "ppo":
        return PPOWeightPolicy(
            model,
            lookback_window=lookback,
            max_position_size=max_pos,
            deterministic=True,
            regime_features=regime_features,
        )
    if algorithm == "sac":
        return SACWeightPolicy(
            model,
            lookback_window=lookback,
            max_position_size=max_pos,
            deterministic=True,
            regime_features=regime_features,
        )
    if algorithm == "dqn":
        return DQNWeightPolicy(
            model,
            train_result["action_table"],
            lookback_window=lookback,
            deterministic=True,
            regime_features=regime_features,
        )
    raise ValueError(f"Unknown RL algorithm {algorithm}")


def evaluate_rl_on_test(
    algorithm: str,
    train_result: dict[str, Any],
    returns: np.ndarray,
    fold: WalkForwardFold,
    config: dict[str, Any],
    bt_config: BacktestConfig,
    *,
    strategy_name: str,
    tickers: list[str] | None = None,
) -> BacktestResult:
    """Evaluate a frozen model on the unseen test window only."""
    prefix = prefix_returns(returns, fold)
    regime_features = None
    hmm = train_result.get("hmm")
    if is_regime_enabled(config):
        if hmm is None:
            raise ValueError("Regime-aware evaluation requires a train-fitted HMM")
        regime_features = encode_returns(prefix, hmm, config, tickers=tickers)[0]
    inner = _inner_policy(algorithm, train_result, config, regime_features)
    policy = PrefixedBacktestPolicy(inner, prefix, fold.test_start)
    return run_backtest(
        test_returns(returns, fold),
        policy,
        strategy_name=strategy_name,
        config=bt_config,
    )


def observation_at_test_start(
    returns: np.ndarray,
    fold: WalkForwardFold,
    config: dict[str, Any],
    weights: np.ndarray,
    *,
    regime_vec: np.ndarray | None = None,
) -> np.ndarray:
    """Observation used on the first test day (lookback from before the test)."""
    from src.environment.portfolio_env import build_observation

    lookback = int(config["environment"]["lookback_window"])
    prefix = prefix_returns(returns, fold)
    return build_observation(prefix, fold.test_start, lookback, weights, regime_vec=regime_vec)
