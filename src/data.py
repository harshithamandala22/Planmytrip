"""Data download and validation utilities."""
import pandas as pd
import yfinance as yf


def download_stock_data(ticker: str, start: str, end: str | None = None) -> pd.DataFrame:
    """Download daily OHLCV data and return a clean, date-indexed DataFrame."""
    df = yf.download(ticker, start=start, end=end, auto_adjust=True, progress=False)
    if df.empty:
        raise ValueError(f"No data returned for {ticker}. Check the ticker and dates.")
    # yfinance can return a MultiIndex even for a single ticker in some versions.
    if isinstance(df.columns, pd.MultiIndex):
        df.columns = df.columns.get_level_values(0)
    df = df[~df.index.duplicated(keep="first")].sort_index().dropna(how="all")
    df.index.name = "Date"
    return df


def save_raw_data(df: pd.DataFrame, ticker: str, path) -> None:
    """Save downloaded data so the project can be reproduced without re-downloading."""
    df.to_csv(path / f"{ticker.upper()}_raw.csv")


def download_intraday_data(ticker: str) -> pd.DataFrame:
    """Fetch the latest one-minute bars for display only.

    Yahoo Finance intraday data may be delayed, incomplete, or unavailable outside
    market hours. It is deliberately not used as input to the daily model because
    that model is trained on completed daily candles.
    """
    df = yf.download(ticker, period="1d", interval="1m", auto_adjust=True, progress=False)
    if df.empty:
        raise ValueError("No intraday data is currently available.")
    if isinstance(df.columns, pd.MultiIndex):
        df.columns = df.columns.get_level_values(0)
    return df[~df.index.duplicated(keep="last")].sort_index().dropna(how="all")
