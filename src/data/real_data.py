"""Real historical market data download, caching, and loading."""

from __future__ import annotations

import json
from dataclasses import asdict, dataclass
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Protocol

import numpy as np
import pandas as pd

from src.data.preprocessing import MISSING_VALUE_HANDLING, prices_to_returns
from src.utils.config import get_project_root


@dataclass
class DatasetMetadata:
    """Metadata describing a processed return dataset."""

    tickers: list[str]
    start_date: str
    end_date: str
    n_observations: int
    n_assets: int
    missing_value_handling: str
    data_source: str
    rows_dropped_alignment: int
    rows_dropped_returns: int
    created_at: str
    cache_path: str


class DataProvider(Protocol):
    """Replaceable data provider interface."""

    def download(
        self,
        tickers: list[str],
        start_date: str,
        end_date: str | None,
    ) -> pd.DataFrame:
        """Return a DataFrame indexed by date with one column per ticker."""
        ...


class YFinanceProvider:
    """Download adjusted prices via yfinance."""

    def download(
        self,
        tickers: list[str],
        start_date: str,
        end_date: str | None,
    ) -> pd.DataFrame:
        import yfinance as yf

        raw = yf.download(
            tickers,
            start=start_date,
            end=end_date,
            auto_adjust=True,
            progress=False,
            threads=True,
        )
        if raw.empty:
            raise ValueError(
                f"No data returned for tickers={tickers}, "
                f"start={start_date}, end={end_date}"
            )
        prices = _extract_close_prices(raw, tickers)
        prices.index = pd.to_datetime(prices.index).tz_localize(None)
        prices = prices.sort_index()
        return prices


def _extract_close_prices(raw: pd.DataFrame, tickers: list[str]) -> pd.DataFrame:
    """Parse yfinance output into a single-level column price DataFrame."""
    if isinstance(raw.columns, pd.MultiIndex):
        level0 = raw.columns.get_level_values(0)
        if "Close" in level0:
            prices = raw["Close"].copy()
        elif "Adj Close" in level0:
            prices = raw["Adj Close"].copy()
        else:
            raise ValueError(f"Unexpected yfinance columns: {raw.columns.tolist()}")
        if isinstance(prices, pd.Series):
            prices = prices.to_frame(name=tickers[0])
    else:
        if "Close" in raw.columns:
            col = "Close"
        elif "Adj Close" in raw.columns:
            col = "Adj Close"
        else:
            raise ValueError(f"Unexpected yfinance columns: {raw.columns.tolist()}")
        prices = raw[[col]].rename(columns={col: tickers[0]})

    return prices[tickers] if len(tickers) > 1 else prices


def _resolve_path(path: str | Path) -> Path:
    """Resolve a path relative to project root if not absolute."""
    path = Path(path)
    if path.is_absolute():
        return path
    return get_project_root() / path


def build_metadata(
    returns: pd.DataFrame,
    tickers: list[str],
    data_source: str,
    cache_path: Path,
    rows_dropped_alignment: int,
    rows_dropped_returns: int,
) -> DatasetMetadata:
    """Create metadata from a processed return DataFrame."""
    return DatasetMetadata(
        tickers=tickers,
        start_date=str(returns.index[0].date()),
        end_date=str(returns.index[-1].date()),
        n_observations=len(returns),
        n_assets=len(tickers),
        missing_value_handling=MISSING_VALUE_HANDLING,
        data_source=data_source,
        rows_dropped_alignment=rows_dropped_alignment,
        rows_dropped_returns=rows_dropped_returns,
        created_at=datetime.now(timezone.utc).isoformat(),
        cache_path=str(cache_path),
    )


def save_dataset(
    returns: pd.DataFrame,
    metadata: DatasetMetadata,
    cache_path: str | Path,
    metadata_path: str | Path | None = None,
) -> Path:
    """Persist processed returns and metadata to disk."""
    cache_path = _resolve_path(cache_path)
    cache_path.parent.mkdir(parents=True, exist_ok=True)
    returns.to_parquet(cache_path)

    meta_path = (
        _resolve_path(metadata_path)
        if metadata_path is not None
        else cache_path.with_suffix(".metadata.json")
    )
    meta_path.parent.mkdir(parents=True, exist_ok=True)
    with open(meta_path, "w", encoding="utf-8") as f:
        json.dump(asdict(metadata), f, indent=2)

    return cache_path


def load_cached_dataset(
    cache_path: str | Path,
    metadata_path: str | Path | None = None,
) -> dict[str, Any]:
    """Load processed returns and metadata from disk."""
    cache_path = _resolve_path(cache_path)
    if not cache_path.exists():
        raise FileNotFoundError(f"Cached dataset not found: {cache_path}")

    returns_df = pd.read_parquet(cache_path)
    returns_df.index = pd.to_datetime(returns_df.index)

    meta_path = (
        _resolve_path(metadata_path)
        if metadata_path is not None
        else cache_path.with_suffix(".metadata.json")
    )
    if not meta_path.exists():
        raise FileNotFoundError(f"Metadata file not found: {meta_path}")

    with open(meta_path, encoding="utf-8") as f:
        metadata = json.load(f)

    return {
        "returns_df": returns_df,
        "returns": returns_df.to_numpy(dtype=np.float64),
        "dates": returns_df.index,
        "tickers": list(returns_df.columns),
        "metadata": metadata,
    }


def download_and_process(
    tickers: list[str],
    start_date: str,
    end_date: str | None,
    *,
    data_source: str = "yfinance",
    provider: DataProvider | None = None,
    cache_path: str | Path | None = None,
    metadata_path: str | Path | None = None,
) -> dict[str, Any]:
    """Download, preprocess, cache, and return the dataset."""
    if provider is None:
        if data_source != "yfinance":
            raise ValueError(f"Unsupported data source: {data_source}")
        provider = YFinanceProvider()

    prices = provider.download(tickers, start_date, end_date)
    returns_df, stats = prices_to_returns(prices, tickers)

    if returns_df.empty:
        raise ValueError("Preprocessing produced an empty return dataset.")

    resolved_cache = _resolve_path(cache_path) if cache_path else None
    metadata = build_metadata(
        returns_df,
        tickers,
        data_source,
        resolved_cache or Path("data/processed/etf_returns.parquet"),
        stats["rows_dropped_alignment"],
        stats["rows_dropped_returns"],
    )

    if cache_path is not None:
        save_dataset(returns_df, metadata, cache_path, metadata_path)

    return {
        "returns_df": returns_df,
        "returns": returns_df.to_numpy(dtype=np.float64),
        "dates": returns_df.index,
        "tickers": tickers,
        "metadata": asdict(metadata),
        "preprocessing_stats": stats,
    }


def get_data_config(config: dict[str, Any]) -> dict[str, Any]:
    """Extract and validate the data section from a config dict."""
    if "data" not in config:
        raise KeyError("Config missing 'data' section")
    data_cfg = config["data"]
    tickers = data_cfg.get("tickers")
    if not tickers:
        raise ValueError("data.tickers must be a non-empty list")
    return data_cfg


def load_or_download(config: dict[str, Any], force_download: bool = False) -> dict[str, Any]:
    """Load cached data or download if cache is missing."""
    data_cfg = get_data_config(config)
    cache_path = data_cfg["cache_path"]
    metadata_path = data_cfg.get("metadata_path")

    resolved_cache = _resolve_path(cache_path)
    if not force_download and resolved_cache.exists():
        return load_cached_dataset(cache_path, metadata_path)

    return download_and_process(
        tickers=data_cfg["tickers"],
        start_date=data_cfg["start_date"],
        end_date=data_cfg.get("end_date"),
        data_source=data_cfg.get("source", "yfinance"),
        cache_path=cache_path,
        metadata_path=metadata_path,
    )
