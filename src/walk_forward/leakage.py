"""Helpers for walk-forward look-ahead tests. Fitting uses train data only."""

from __future__ import annotations

from typing import Any

import numpy as np

from src.baselines.markowitz import estimate_mu_cov
from src.regime.features import features_from_asset_returns
from src.regime.observe import fit_hmm_on_returns
from src.risk.cvar import rolling_cvar_loss
from src.walk_forward.folds import WalkForwardFold
from src.walk_forward.rl import training_returns


def train_feature_matrix(
    returns: np.ndarray,
    fold: WalkForwardFold,
    config: dict[str, Any],
    *,
    tickers: list[str] | None = None,
) -> np.ndarray:
    """HMM features computed on the train window only."""
    regime = config.get("regime") or {}
    proxy = str(regime.get("proxy", "equal_weight"))
    vol_window = int(regime.get("vol_window", 21))
    _, feats = features_from_asset_returns(
        training_returns(returns, fold),
        vol_window=vol_window,
        proxy=proxy,
        tickers=tickers,
    )
    return feats


def fitting_snapshot(
    returns: np.ndarray,
    fold: WalkForwardFold,
    config: dict[str, Any],
    *,
    tickers: list[str] | None = None,
) -> dict[str, np.ndarray]:
    """Train-only statistics used by Markowitz and the HMM."""
    train = training_returns(returns, fold)
    mu, cov = estimate_mu_cov(train, annualize=True)
    hmm, _, feats = fit_hmm_on_returns(train, config, tickers=tickers)
    return {
        "train_mean": train.mean(axis=0).copy(),
        "train_std": train.std(axis=0).copy(),
        "mu": mu.copy(),
        "cov": cov.copy(),
        "hmm_feat_mean": hmm.feat_mean_.copy(),
        "hmm_feat_std": hmm.feat_std_.copy(),
        "hmm_means": np.asarray(hmm.model.means_, dtype=np.float64).copy(),
        "train_features": feats.copy(),
    }


def cvar_at_decision(
    realized_net_returns: np.ndarray,
    *,
    step: int,
    window: int = 60,
    confidence_level: float = 0.95,
) -> float | None:
    """CVaR available before earning the return at ``step``.

    Uses ``realized_net_returns[:step]`` only. Future and current-period
    returns are excluded.
    """
    history = np.asarray(realized_net_returns[:step], dtype=np.float64)
    return rolling_cvar_loss(
        history, window=window, confidence_level=confidence_level, min_observations=2
    )


def mutate_from(returns: np.ndarray, start: int, *, scale: float = 3.0, seed: int = 0) -> np.ndarray:
    """Copy ``returns`` and scramble rows ``start:`` (future / test)."""
    out = np.asarray(returns, dtype=np.float64).copy()
    rng = np.random.default_rng(seed)
    if start < len(out):
        out[start:] = rng.normal(scale * 0.02, 0.05, size=out[start:].shape)
    return out
