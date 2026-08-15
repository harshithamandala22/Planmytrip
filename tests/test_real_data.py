"""Tests for real data pipeline (mock provider, no network)."""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd
import pytest

from src.data.real_data import (
    download_and_process,
    load_cached_dataset,
    load_or_download,
    build_metadata,
)


TICKERS = ["SPY", "QQQ", "IEF", "TLT", "GLD", "VNQ", "DBC", "EFA"]


class MockProvider:
    """In-memory price provider for offline tests."""

    def __init__(self, prices: pd.DataFrame) -> None:
        self.prices = prices
        self.last_request: tuple[list[str], str, str | None] | None = None

    def download(
        self,
        tickers: list[str],
        start_date: str,
        end_date: str | None,
    ) -> pd.DataFrame:
        self.last_request = (tickers, start_date, end_date)
        return self.prices[tickers].copy()


def _synthetic_prices(n_days: int = 100, tickers: list[str] | None = None) -> pd.DataFrame:
    tickers = tickers or TICKERS
    dates = pd.bdate_range("2015-01-01", periods=n_days)
    rng = np.random.default_rng(42)
    data = {}
    for t in tickers:
        data[t] = 100.0 * np.exp(np.cumsum(rng.normal(0.0002, 0.008, n_days)))
    return pd.DataFrame(data, index=dates)


class TestRealData:
    def test_download_and_process_dimensions(self):
        prices = _synthetic_prices(120)
        provider = MockProvider(prices)
        result = download_and_process(
            TICKERS,
            "2015-01-01",
            "2015-06-30",
            provider=provider,
        )
        assert result["returns"].shape[1] == 8
        assert result["returns"].ndim == 2
        assert len(result["dates"]) == result["returns"].shape[0]
        assert not np.isnan(result["returns"]).any()

    def test_ticker_configuration_respected(self):
        subset = ["SPY", "QQQ", "IEF"]
        prices = _synthetic_prices(60, tickers=subset)
        provider = MockProvider(prices)
        result = download_and_process(
            subset,
            "2015-01-01",
            None,
            provider=provider,
        )
        assert result["tickers"] == subset
        assert result["returns"].shape[1] == 3
        assert provider.last_request is not None
        assert provider.last_request[0] == subset

    def test_cache_save_and_load(self, tmp_path: Path):
        prices = _synthetic_prices(80)
        provider = MockProvider(prices)
        cache_path = tmp_path / "returns.parquet"
        meta_path = tmp_path / "returns.metadata.json"

        download_and_process(
            TICKERS,
            "2015-01-01",
            None,
            provider=provider,
            cache_path=cache_path,
            metadata_path=meta_path,
        )

        assert cache_path.exists()
        assert meta_path.exists()

        loaded = load_cached_dataset(cache_path, meta_path)
        assert loaded["returns"].shape[1] == 8
        assert loaded["metadata"]["n_assets"] == 8
        assert loaded["metadata"]["data_source"] == "yfinance"
        assert "missing_value_handling" in loaded["metadata"]
        assert loaded["returns_df"].isna().sum().sum() == 0

    def test_load_or_download_uses_cache(self, tmp_path: Path, monkeypatch):
        prices = _synthetic_prices(80)
        provider = MockProvider(prices)
        cache_path = tmp_path / "returns.parquet"
        meta_path = tmp_path / "returns.metadata.json"

        download_and_process(
            TICKERS,
            "2015-01-01",
            None,
            provider=provider,
            cache_path=cache_path,
            metadata_path=meta_path,
        )

        config = {
            "data": {
                "source": "yfinance",
                "tickers": TICKERS,
                "start_date": "2015-01-01",
                "end_date": None,
                "cache_path": str(cache_path),
                "metadata_path": str(meta_path),
            }
        }

        def fail_download(*args, **kwargs):
            raise RuntimeError("Should not download when cache exists")

        monkeypatch.setattr(
            "src.data.real_data.download_and_process",
            fail_download,
        )
        result = load_or_download(config)
        assert result["returns"].shape[1] == 8

    def test_metadata_fields(self, tmp_path: Path):
        prices = _synthetic_prices(50)
        returns_df, stats = __import__(
            "src.data.preprocessing", fromlist=["prices_to_returns"]
        ).prices_to_returns(prices, TICKERS)

        metadata = build_metadata(
            returns_df,
            TICKERS,
            "mock",
            tmp_path / "x.parquet",
            stats["rows_dropped_alignment"],
            stats["rows_dropped_returns"],
        )
        assert metadata.n_assets == 8
        assert metadata.n_observations == len(returns_df)
        assert metadata.start_date <= metadata.end_date

    def test_aligned_dates_monotonic(self):
        prices = _synthetic_prices(90)
        provider = MockProvider(prices)
        result = download_and_process(TICKERS, "2015-01-01", None, provider=provider)
        dates = result["dates"]
        assert dates.is_monotonic_increasing

    def test_handles_sparse_missing_safely(self):
        dates = pd.bdate_range("2015-01-01", periods=60)
        prices = _synthetic_prices(60)
        prices.iloc[10, 0] = np.nan
        prices.iloc[30, 3] = np.nan
        provider = MockProvider(prices)
        result = download_and_process(TICKERS, "2015-01-01", None, provider=provider)
        assert np.isfinite(result["returns"]).all()
        assert result["preprocessing_stats"]["rows_dropped_alignment"] == 2
