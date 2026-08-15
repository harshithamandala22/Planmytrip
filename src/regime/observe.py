"""Attach causal HMM regime encodings to return paths for RL observations."""

from __future__ import annotations

from typing import Any, Sequence

import numpy as np

from src.regime.features import features_from_asset_returns
from src.regime.hmm import MarketRegimeHMM, decision_time_onehot, hmm_from_config


def _proxy_kwargs(config: dict[str, Any], tickers: Sequence[str] | None) -> dict[str, Any]:
    regime = config.get("regime") or {}
    proxy = str(regime.get("proxy", "equal_weight"))
    vol_window = int(regime.get("vol_window", 21))
    return {
        "vol_window": vol_window,
        "proxy": proxy,
        "tickers": tickers,
    }


def encode_features(
    hmm: MarketRegimeHMM,
    features: np.ndarray,
    *,
    encoding: str = "onehot",
) -> np.ndarray:
    """Decision-time regime encoding of shape (T, extra_dim)."""
    onehot = decision_time_onehot(hmm, features)
    encoding = encoding.lower()
    if encoding == "onehot":
        return onehot.astype(np.float64)
    if encoding == "index":
        return onehot.argmax(axis=1).astype(np.float64)[:, None]
    raise ValueError(f"Unknown regime encoding: {encoding}")


def encode_returns(
    returns: np.ndarray,
    hmm: MarketRegimeHMM,
    config: dict[str, Any],
    *,
    tickers: Sequence[str] | None = None,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Returns (encoding, proxy_returns, features) for one (T, n_assets) path."""
    regime = config.get("regime") or {}
    encoding = str(regime.get("encoding", "onehot"))
    proxy_r, feats = features_from_asset_returns(
        returns, **_proxy_kwargs(config, tickers)
    )
    return encode_features(hmm, feats, encoding=encoding), proxy_r, feats


def fit_hmm_on_returns(
    returns: np.ndarray,
    config: dict[str, Any],
    *,
    tickers: Sequence[str] | None = None,
) -> tuple[MarketRegimeHMM, np.ndarray, np.ndarray]:
    """Fit HMM on a single training return path. Does not see eval data."""
    hmm = hmm_from_config(config)
    proxy_r, feats = features_from_asset_returns(
        returns, **_proxy_kwargs(config, tickers)
    )
    hmm.fit(feats)
    return hmm, proxy_r, feats


def fit_hmm_on_returns_pool(
    trajectories: np.ndarray,
    config: dict[str, Any],
    *,
    tickers: Sequence[str] | None = None,
) -> MarketRegimeHMM:
    """Fit HMM on concatenated training trajectories (synthetic pool)."""
    if trajectories.ndim != 3:
        raise ValueError("trajectories must have shape (n_traj, T, n_assets)")
    hmm = hmm_from_config(config)
    feats_list = [
        features_from_asset_returns(traj, **_proxy_kwargs(config, tickers))[1]
        for traj in trajectories
    ]
    x = np.concatenate(feats_list, axis=0)
    lengths = [len(f) for f in feats_list]
    hmm.fit(x, lengths=lengths)
    return hmm


def encode_pool(
    trajectories: np.ndarray,
    hmm: MarketRegimeHMM,
    config: dict[str, Any],
    *,
    tickers: Sequence[str] | None = None,
) -> np.ndarray:
    """(n_traj, T, extra_dim) decision-time encodings for a return pool."""
    if trajectories.ndim != 3:
        raise ValueError("trajectories must have shape (n_traj, T, n_assets)")
    encoded = [
        encode_returns(traj, hmm, config, tickers=tickers)[0] for traj in trajectories
    ]
    return np.stack(encoded, axis=0)
