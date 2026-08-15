"""Gymnasium portfolio trading environment."""

from __future__ import annotations

from typing import Any

import gymnasium as gym
import numpy as np
from gymnasium import spaces

from src.environment.accounting import (
    compute_portfolio_return,
    compute_slippage,
    compute_transaction_cost,
    compute_turnover,
    normalize_weights,
    update_portfolio_value,
    validate_position_constraint,
)
from src.risk.cvar import rolling_cvar_loss
from src.risk.drawdown import update_drawdown


def build_observation(
    returns_data: np.ndarray,
    current_step: int,
    lookback_window: int,
    weights: np.ndarray,
    regime_vec: np.ndarray | None = None,
) -> np.ndarray:
    """Build the observation available at ``current_step``.

    Uses only returns in ``[current_step - lookback, current_step)``.
    The return at ``current_step`` is NOT included — that return is realized
    after the action is chosen.

    ``regime_vec`` is optional. When omitted the observation matches Phases 1–8.
    Callers must pass a regime encoding that does not use return[t] / future data.
    """
    n_assets = returns_data.shape[1]
    start = current_step - lookback_window
    if start >= 0:
        recent = returns_data[start:current_step]
    else:
        pad = np.zeros((-start, n_assets), dtype=np.float64)
        recent = np.concatenate([pad, returns_data[0:current_step]], axis=0)
    base = np.concatenate([recent.flatten(), weights]).astype(np.float32)
    if regime_vec is None:
        return base
    extra = np.asarray(regime_vec, dtype=np.float32).ravel()
    return np.concatenate([base, extra])


class PortfolioEnv(gym.Env):
    """Multi-asset portfolio allocation environment.

    Temporal order at step t (``current_step``):
        1. Observe returns in [t - lookback, t) and current weights.
        2. Compute CVaR from *already realized* net returns (not return[t]).
        3. Agent chooses target weights (action).
        4. Portfolio earns ``returns[t]`` on the *previous* weights.
        5. Transaction cost and slippage are charged on the weight change.
        6. Drawdown is updated from the new wealth.
        7. Reward = net economic return minus optional shaping penalties.
        8. t advances to t+1.

    Reward penalties (turnover / drawdown / CVaR) do **not** change wealth.
    """

    metadata = {"render_modes": []}

    def __init__(
        self,
        returns_data: np.ndarray,
        *,
        initial_portfolio_value: float = 100_000.0,
        lookback_window: int = 5,
        max_position_size: float = 1.0,
        transaction_cost_bps: float = 10.0,
        slippage_bps: float = 0.0,
        turnover_penalty: float = 0.0,
        drawdown_penalty: float = 0.0,
        cvar_penalty: float = 0.0,
        cvar_window: int = 60,
        cvar_confidence: float = 0.95,
        max_turnover: float | None = None,
        seed: int | None = None,
        returns_pool: np.ndarray | None = None,
        regime_enabled: bool = False,
        n_regimes: int = 3,
        regime_encoding: str = "onehot",
        regime_features: np.ndarray | None = None,
        regime_features_pool: np.ndarray | None = None,
    ) -> None:
        super().__init__()

        if returns_data.ndim != 2:
            raise ValueError("returns_data must have shape (T, n_assets)")

        self.returns_data = returns_data.astype(np.float64)
        self.returns_pool = (
            None if returns_pool is None else np.asarray(returns_pool, dtype=np.float64)
        )
        if self.returns_pool is not None:
            if self.returns_pool.ndim != 3:
                raise ValueError("returns_pool must have shape (n_traj, T, n_assets)")
            if self.returns_pool.shape[-1] != self.returns_data.shape[1]:
                raise ValueError("returns_pool n_assets must match returns_data")
        self.n_steps, self.n_assets = self.returns_data.shape
        validate_position_constraint(self.n_assets, max_position_size)
        self.initial_portfolio_value = initial_portfolio_value
        self.lookback_window = lookback_window
        self.max_position_size = max_position_size
        self.transaction_cost_bps = transaction_cost_bps
        self.slippage_bps = slippage_bps
        self.turnover_penalty = turnover_penalty
        self.drawdown_penalty = drawdown_penalty
        self.cvar_penalty = cvar_penalty
        self.cvar_window = cvar_window
        self.cvar_confidence = cvar_confidence
        self.max_turnover = max_turnover
        self.regime_enabled = bool(regime_enabled)
        self.n_regimes = int(n_regimes)
        self.regime_encoding = str(regime_encoding).lower()
        self.regime_features_pool = (
            None
            if regime_features_pool is None
            else np.asarray(regime_features_pool, dtype=np.float64)
        )
        self._regime_features_init = (
            None if regime_features is None else np.asarray(regime_features, dtype=np.float64)
        )
        self.regime_features: np.ndarray | None = None
        if self.regime_enabled:
            if self.regime_encoding not in {"onehot", "index"}:
                raise ValueError(f"Unknown regime_encoding: {self.regime_encoding}")
            if self._regime_features_init is None and self.regime_features_pool is None:
                raise ValueError(
                    "regime_enabled=True requires regime_features or regime_features_pool"
                )

        min_steps = lookback_window + 1
        if self.n_steps < min_steps:
            raise ValueError(
                f"returns_data needs at least {min_steps} steps, got {self.n_steps}"
            )

        self.action_space = spaces.Box(
            low=0.0,
            high=float(max_position_size),
            shape=(self.n_assets,),
            dtype=np.float32,
        )
        extra = self._regime_obs_dim()
        obs_dim = lookback_window * self.n_assets + self.n_assets + extra
        self.observation_space = spaces.Box(
            low=-np.inf, high=np.inf, shape=(obs_dim,), dtype=np.float32
        )

        self._rng = np.random.default_rng(seed)
        self._reset_internal_state()

    def _reset_internal_state(self) -> None:
        self._active_pool_index = 0
        if self.returns_pool is not None:
            idx = int(self._rng.integers(len(self.returns_pool)))
            self._active_pool_index = idx
            self.returns_data = self.returns_pool[idx]
            self.n_steps, self.n_assets = self.returns_data.shape
        self.current_step = self.lookback_window
        self.portfolio_value = self.initial_portfolio_value
        self.peak_value = self.initial_portfolio_value
        self.max_drawdown_signed = 0.0
        self.current_drawdown = 0.0
        self.weights = np.full(self.n_assets, 1.0 / self.n_assets, dtype=np.float64)
        self.return_history: list[float] = []
        self.weight_history: list[np.ndarray] = []
        self.value_history: list[float] = [self.initial_portfolio_value]
        self.turnover_history: list[float] = []
        self.txn_cost_history: list[float] = []
        self.slippage_history: list[float] = []
        self.net_return_history: list[float] = []
        self._select_regime_features()

    def _regime_obs_dim(self) -> int:
        if not self.regime_enabled:
            return 0
        if self.regime_encoding == "onehot":
            return self.n_regimes
        return 1

    def _select_regime_features(self) -> None:
        if not self.regime_enabled:
            self.regime_features = None
            return
        if self.returns_pool is not None:
            if self.regime_features_pool is None:
                raise ValueError(
                    "returns_pool with regime_enabled requires regime_features_pool"
                )
            if self.regime_features_pool.shape[0] != len(self.returns_pool):
                raise ValueError("regime_features_pool n_traj must match returns_pool")
            self.regime_features = self.regime_features_pool[self._active_pool_index]
        elif self._regime_features_init is not None:
            self.regime_features = self._regime_features_init
        else:
            raise ValueError("Regime features missing after reset")
        extra = self._regime_obs_dim()
        rf = self.regime_features
        if rf.ndim != 2 or rf.shape[1] != extra:
            raise ValueError(
                f"regime_features shape {rf.shape} incompatible with extra dim {extra}"
            )
        if rf.shape[0] < self.n_steps:
            raise ValueError("regime_features length must cover all return steps")
        if self.regime_encoding == "onehot":
            if np.any(rf < -1e-8) or np.any(rf > 1.0 + 1e-8):
                raise ValueError("one-hot regime features must be in [0, 1]")
            row_sums = rf.sum(axis=1)
            if not np.allclose(row_sums, 1.0, atol=1e-6):
                raise ValueError("one-hot regime rows must sum to 1")

    def _regime_vec_at(self, step: int) -> np.ndarray | None:
        if not self.regime_enabled or self.regime_features is None:
            return None
        t = min(max(step, 0), len(self.regime_features) - 1)
        return self.regime_features[t]

    def _regime_info(self, step: int) -> dict[str, Any]:
        if not self.regime_enabled:
            return {}
        vec = self._regime_vec_at(step)
        if vec is None:
            return {}
        if self.regime_encoding == "onehot":
            idx = int(np.argmax(vec))
        else:
            idx = int(np.rint(float(np.asarray(vec).ravel()[0])))
        return {
            "regime_index": idx,
            "regime_onehot": np.asarray(vec, dtype=np.float64).copy(),
        }

    def _get_observation(self) -> np.ndarray:
        return build_observation(
            self.returns_data,
            self.current_step,
            self.lookback_window,
            self.weights,
            regime_vec=self._regime_vec_at(self.current_step),
        )

    def _past_cvar(self) -> tuple[float, float]:
        """CVaR from realized net returns only (excludes the current period)."""
        cvar = rolling_cvar_loss(
            np.array(self.net_return_history, dtype=np.float64),
            window=self.cvar_window,
            confidence_level=self.cvar_confidence,
            min_observations=2,
        )
        if cvar is None:
            return 0.0, 0.0
        penalty = self.cvar_penalty * cvar if self.cvar_penalty > 0 else 0.0
        return float(cvar), float(penalty)

    def reset(
        self,
        *,
        seed: int | None = None,
        options: dict[str, Any] | None = None,
    ) -> tuple[np.ndarray, dict[str, Any]]:
        super().reset(seed=seed)
        if seed is not None:
            self._rng = np.random.default_rng(seed)
        self._reset_internal_state()
        info = self._info_dict(
            turnover=0.0,
            txn_cost=0.0,
            transaction_cost=0.0,
            slippage_cost=0.0,
            total_trading_cost=0.0,
            gross_return=0.0,
            net_return=0.0,
            turnover_penalty=0.0,
            current_drawdown=0.0,
            drawdown=0.0,
            drawdown_penalty=0.0,
            running_max=self.peak_value,
            max_drawdown=0.0,
            cvar=0.0,
            cvar_penalty=0.0,
            reward=0.0,
        )
        info.update(self._regime_info(self.current_step))
        return self._get_observation(), info

    def step(
        self, action: np.ndarray
    ) -> tuple[np.ndarray, float, bool, bool, dict[str, Any]]:
        cvar, cvar_penalty = self._past_cvar()
        decision_step = self.current_step

        new_weights = normalize_weights(action, self.max_position_size)
        turnover = compute_turnover(new_weights, self.weights)
        txn_cost_frac = compute_transaction_cost(turnover, self.transaction_cost_bps)
        slippage_frac = compute_slippage(turnover, self.slippage_bps / 10_000.0)
        total_trading_cost = txn_cost_frac + slippage_frac

        asset_returns = self.returns_data[self.current_step]
        gross_return = compute_portfolio_return(self.weights, asset_returns)
        net_return = gross_return - total_trading_cost

        turnover_penalty = self.turnover_penalty * turnover if self.turnover_penalty > 0 else 0.0

        new_value = update_portfolio_value(
            self.portfolio_value, gross_return, txn_cost_frac, slippage_frac
        )
        dd_state = update_drawdown(new_value, self.peak_value, self.max_drawdown_signed)
        self.peak_value = dd_state.running_max
        self.current_drawdown = dd_state.current_drawdown
        self.max_drawdown_signed = dd_state.max_drawdown
        drawdown_penalty = (
            self.drawdown_penalty * dd_state.magnitude if self.drawdown_penalty > 0 else 0.0
        )

        reward = net_return - turnover_penalty - drawdown_penalty - cvar_penalty

        self.portfolio_value = new_value
        self.weights = new_weights
        self.current_step += 1
        self.return_history.append(gross_return)
        self.net_return_history.append(float(net_return))
        self.weight_history.append(new_weights.copy())
        self.value_history.append(new_value)
        self.turnover_history.append(turnover)
        self.txn_cost_history.append(txn_cost_frac)
        self.slippage_history.append(slippage_frac)

        terminated = self.current_step >= self.n_steps
        truncated = False

        obs = self._get_observation() if not terminated else np.zeros(
            self.observation_space.shape, dtype=np.float32
        )
        info = self._info_dict(
            gross_return=gross_return,
            transaction_cost=txn_cost_frac,
            txn_cost=txn_cost_frac,
            slippage_cost=slippage_frac,
            slippage=slippage_frac,
            total_trading_cost=total_trading_cost,
            net_return=net_return,
            turnover=turnover,
            turnover_penalty=turnover_penalty,
            current_drawdown=self.current_drawdown,
            drawdown=dd_state.magnitude,
            drawdown_penalty=drawdown_penalty,
            running_max=self.peak_value,
            max_drawdown=self.max_drawdown_signed,
            cvar=cvar,
            cvar_penalty=cvar_penalty,
            portfolio_return=gross_return,
            reward=float(reward),
        )
        info.update(self._regime_info(decision_step))
        return obs, float(reward), terminated, truncated, info

    def _info_dict(self, **kwargs: Any) -> dict[str, Any]:
        info = {
            "portfolio_value": self.portfolio_value,
            "weights": self.weights.copy(),
            "step": self.current_step,
        }
        info.update(kwargs)
        return info
