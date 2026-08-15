"""Price alignment, return computation, and cleaning utilities.

All transformations are causal: no future observations are used to
transform past values. We do not normalize, scale, or fit any model here.
"""

from __future__ import annotations

from typing import Any

import numpy as np
import pandas as pd

MISSING_VALUE_HANDLING = (
    "Inner join on common trading dates across all tickers; "
    "rows with any missing price dropped before return calculation; "
    "return rows with NaN or infinite values removed. "
    "No forward-fill, backward-fill, or global normalization."
)


def validate_price_frame(prices: pd.DataFrame, tickers: list[str]) -> None:
    """Ensure the price DataFrame has the expected tickers."""
    missing = set(tickers) - set(prices.columns)
    if missing:
        raise ValueError(f"Downloaded data missing tickers: {sorted(missing)}")
    extra = set(prices.columns) - set(tickers)
    if extra:
        raise ValueError(f"Unexpected tickers in price data: {sorted(extra)}")


def align_prices(prices: pd.DataFrame, tickers: list[str]) -> tuple[pd.DataFrame, int]:
    """Align all assets to common trading dates via inner join.

    Returns aligned prices (sorted ascending) and the number of rows dropped.
    """
    validate_price_frame(prices, tickers)
    ordered = prices[tickers].copy()
    ordered.index = pd.to_datetime(ordered.index)
    ordered = ordered.sort_index()

    n_before = len(ordered)
    aligned = ordered.dropna(how="any")
    n_dropped = n_before - len(aligned)
    return aligned, n_dropped


def compute_daily_returns(prices: pd.DataFrame) -> pd.DataFrame:
    """Compute simple daily returns: r_t = P_t / P_{t-1} - 1."""
    returns = prices.pct_change()
    returns = returns.iloc[1:]  # first row is NaN by construction
    return returns


def clean_returns(returns: pd.DataFrame) -> tuple[pd.DataFrame, int]:
    """Remove rows containing NaN or infinite return values."""
    n_before = len(returns)
    cleaned = returns.replace([np.inf, -np.inf], np.nan).dropna(how="any")
    n_dropped = n_before - len(cleaned)
    return cleaned, n_dropped


def prices_to_returns(
    prices: pd.DataFrame,
    tickers: list[str],
) -> tuple[pd.DataFrame, dict[str, Any]]:
    """Full preprocessing pipeline: align -> returns -> clean."""
    aligned, rows_dropped_alignment = align_prices(prices, tickers)
    returns = compute_daily_returns(aligned)
    cleaned, rows_dropped_returns = clean_returns(returns)

    stats = {
        "rows_dropped_alignment": rows_dropped_alignment,
        "rows_dropped_returns": rows_dropped_returns,
        "n_price_observations": len(aligned),
        "n_return_observations": len(cleaned),
        "missing_value_handling": MISSING_VALUE_HANDLING,
    }
    return cleaned, stats
