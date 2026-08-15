"""Causal market features for HMM regime detection.

Features at time t use observations at or before t only:
    market_return[t]  = proxy return at t
    rolling_vol[t]    = std of proxy returns in [t - W + 1, t]  (inclusive)

The window is trailing, never centered, and never uses returns after t.
"""

from __future__ import annotations

from typing import Sequence

import numpy as np


def equal_weight_proxy(returns: np.ndarray) -> np.ndarray:
    """Equal-weight cross-sectional mean return (synthetic broad-market proxy)."""
    r = np.asarray(returns, dtype=np.float64)
    if r.ndim != 2:
        raise ValueError("returns must have shape (T, n_assets)")
    return r.mean(axis=1)


def ticker_proxy(
    returns: np.ndarray,
    tickers: Sequence[str],
    ticker: str,
) -> np.ndarray:
    """Select one column as the broad-market proxy (default: SPY)."""
    r = np.asarray(returns, dtype=np.float64)
    if r.ndim != 2:
        raise ValueError("returns must have shape (T, n_assets)")
    names = [str(t) for t in tickers]
    if ticker not in names:
        raise KeyError(f"Proxy ticker {ticker!r} not in {names}")
    return r[:, names.index(ticker)].astype(np.float64)


def market_proxy_returns(
    returns: np.ndarray,
    *,
    proxy: str = "equal_weight",
    tickers: Sequence[str] | None = None,
) -> np.ndarray:
    """Build a 1-D broad-market return series.

    ``proxy="equal_weight"`` averages all assets (used for synthetic GBM).
    Otherwise ``proxy`` is a ticker name looked up in ``tickers`` (real data).
    """
    if proxy == "equal_weight":
        return equal_weight_proxy(returns)
    if tickers is None:
        raise ValueError("tickers are required when proxy is a ticker name")
    return ticker_proxy(returns, tickers, proxy)


def causal_rolling_volatility(
    returns: np.ndarray,
    window: int,
    *,
    min_periods: int = 2,
) -> np.ndarray:
    """Trailing (causal) rolling standard deviation.

    ``vol[t]`` = sample std of ``returns[max(0, t-window+1) : t+1]``.
    Before ``min_periods`` observations exist, vol is 0 (defined, not NaN).
    After the warmup index ``window - 1`` the window is full-sized.
    """
    x = np.asarray(returns, dtype=np.float64).ravel()
    if window < 2:
        raise ValueError("window must be >= 2")
    if min_periods < 2:
        raise ValueError("min_periods must be >= 2")
    t_len = len(x)
    vol = np.zeros(t_len, dtype=np.float64)
    for t in range(t_len):
        start = 0 if t + 1 < window else t + 1 - window
        chunk = x[start : t + 1]
        if len(chunk) < min_periods:
            vol[t] = 0.0
        else:
            vol[t] = float(np.std(chunk, ddof=1))
    return vol


def build_hmm_features(
    proxy_returns: np.ndarray,
    *,
    vol_window: int = 21,
    min_periods: int = 2,
) -> np.ndarray:
    """Stack causal features: [market_return, rolling_volatility].

    Returns array of shape (T, 2) with no NaNs.
    """
    r = np.asarray(proxy_returns, dtype=np.float64).ravel()
    vol = causal_rolling_volatility(r, vol_window, min_periods=min_periods)
    features = np.column_stack([r, vol])
    if not np.isfinite(features).all():
        raise ValueError("HMM features contain NaN or Inf")
    return features


def features_from_asset_returns(
    returns: np.ndarray,
    *,
    vol_window: int = 21,
    proxy: str = "equal_weight",
    tickers: Sequence[str] | None = None,
) -> tuple[np.ndarray, np.ndarray]:
    """Convenience: proxy series + (T, 2) feature matrix from asset returns."""
    proxy_r = market_proxy_returns(returns, proxy=proxy, tickers=tickers)
    feats = build_hmm_features(proxy_r, vol_window=vol_window)
    return proxy_r, feats
