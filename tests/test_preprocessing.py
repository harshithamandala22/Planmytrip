"""Tests for preprocessing utilities (no network required)."""

import numpy as np
import pandas as pd
import pytest

from src.data.preprocessing import (
    align_prices,
    clean_returns,
    compute_daily_returns,
    prices_to_returns,
)


def _make_prices(
    dates: pd.DatetimeIndex,
    tickers: list[str],
    *,
    seed: int = 0,
    inject_nan: dict[str, int] | None = None,
) -> pd.DataFrame:
    """Synthetic adjusted price panel."""
    rng = np.random.default_rng(seed)
    n = len(dates)
    data = {}
    for t in tickers:
        log_prices = np.cumsum(rng.normal(0.0003, 0.01, n))
        data[t] = 100.0 * np.exp(log_prices)
    df = pd.DataFrame(data, index=dates)
    if inject_nan:
        for ticker, idx in inject_nan.items():
            df.iloc[idx, df.columns.get_loc(ticker)] = np.nan
    return df


TICKERS = ["SPY", "QQQ", "IEF", "TLT", "GLD", "VNQ", "DBC", "EFA"]


class TestPreprocessing:
    def test_align_prices_same_dates(self):
        dates = pd.bdate_range("2020-01-01", periods=20)
        prices = _make_prices(dates, TICKERS)
        aligned, dropped = align_prices(prices, TICKERS)
        assert len(aligned) == 20
        assert dropped == 0
        assert list(aligned.columns) == TICKERS

    def test_align_drops_rows_with_missing(self):
        dates = pd.bdate_range("2020-01-01", periods=20)
        prices = _make_prices(dates, TICKERS, inject_nan={"SPY": 5, "GLD": 10})
        aligned, dropped = align_prices(prices, TICKERS)
        assert dropped == 2
        assert aligned.isna().sum().sum() == 0

    def test_compute_daily_returns_shape(self):
        dates = pd.bdate_range("2020-01-01", periods=10)
        prices = _make_prices(dates, TICKERS)
        aligned, _ = align_prices(prices, TICKERS)
        returns = compute_daily_returns(aligned)
        assert returns.shape == (9, 8)
        assert returns.isna().sum().sum() == 0

    def test_clean_returns_removes_invalid(self):
        dates = pd.bdate_range("2020-01-01", periods=5)
        prices = _make_prices(dates, TICKERS)
        aligned, _ = align_prices(prices, TICKERS)
        returns = compute_daily_returns(aligned)
        returns.iloc[2, 0] = np.nan
        returns.iloc[3, 1] = np.inf
        cleaned, dropped = clean_returns(returns)
        assert dropped == 2
        assert cleaned.isna().sum().sum() == 0
        assert np.isfinite(cleaned.to_numpy()).all()

    def test_prices_to_returns_no_nans(self):
        dates = pd.bdate_range("2020-01-01", periods=50)
        prices = _make_prices(dates, TICKERS)
        returns, stats = prices_to_returns(prices, TICKERS)
        assert returns.shape[1] == 8
        assert returns.isna().sum().sum() == 0
        assert stats["n_return_observations"] == len(returns)

    def test_missing_ticker_raises(self):
        dates = pd.bdate_range("2020-01-01", periods=10)
        prices = _make_prices(dates, TICKERS[:4])
        with pytest.raises(ValueError, match="missing tickers"):
            align_prices(prices, TICKERS)
