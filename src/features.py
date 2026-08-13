"""Technical indicator and supervised-feature creation."""
import numpy as np
import pandas as pd

# Only these raw OHLCV fields become model inputs (plus engineered columns below).
# Excludes accidental extras from yfinance and never includes the Target.
RAW_FEATURE_COLUMNS = ("Open", "High", "Low", "Close", "Volume")


def add_technical_features(df: pd.DataFrame) -> pd.DataFrame:
    """Add indicators calculated only from information available on each date.

    All rolling / ewm / lag operations are backward-looking, so there is no
    look-ahead bias. Same-day OHLCV is valid for an end-of-day → next-day task.
    """
    data = df.copy()
    close, high, low = data["Close"], data["High"], data["Low"]

    data["Return_1d"] = close.pct_change()
    data["SMA_10"] = close.rolling(10).mean()
    data["SMA_20"] = close.rolling(20).mean()
    data["EMA_10"] = close.ewm(span=10, adjust=False).mean()
    data["Volatility_10"] = data["Return_1d"].rolling(10).std()

    delta = close.diff()
    gain = delta.clip(lower=0).rolling(14).mean()
    loss = -delta.clip(upper=0).rolling(14).mean()
    data["RSI_14"] = 100 - (100 / (1 + gain / loss.replace(0, np.nan)))

    ema12 = close.ewm(span=12, adjust=False).mean()
    ema26 = close.ewm(span=26, adjust=False).mean()
    data["MACD"] = ema12 - ema26
    data["MACD_Signal"] = data["MACD"].ewm(span=9, adjust=False).mean()

    middle = close.rolling(20).mean()
    std = close.rolling(20).std()
    data["BB_Upper"] = middle + 2 * std
    data["BB_Lower"] = middle - 2 * std

    previous_close = close.shift(1)
    true_range = pd.concat(
        [high - low, (high - previous_close).abs(), (low - previous_close).abs()],
        axis=1,
    ).max(axis=1)
    data["ATR_14"] = true_range.rolling(14).mean()

    for lag in (1, 2, 3, 5, 7, 14):
        data[f"Close_Lag_{lag}"] = close.shift(lag)
    for window in (5, 10, 20):
        data[f"Rolling_Mean_{window}"] = close.rolling(window).mean()
        data[f"Rolling_Std_{window}"] = close.rolling(window).std()
    return data


def make_supervised_dataset(df: pd.DataFrame) -> tuple[pd.DataFrame, list[str]]:
    """Create next-day closing-price target and drop rows that lack full history.

    Target[t] = Close[t + 1]. Features on row t use only data through day t.
    """
    data = add_technical_features(df)
    data["Target"] = data["Close"].shift(-1)
    data = data.dropna().copy()

    engineered = [column for column in data.columns if column not in RAW_FEATURE_COLUMNS and column != "Target"]
    features = [column for column in RAW_FEATURE_COLUMNS if column in data.columns] + engineered
    return data, features


def make_prediction_features(df: pd.DataFrame, feature_columns: list[str]) -> pd.DataFrame:
    """Return the newest complete feature row in exactly the training order."""
    data = add_technical_features(df).dropna().copy()
    missing = set(feature_columns).difference(data.columns)
    if missing:
        raise ValueError(f"Missing required model features: {sorted(missing)}")
    return data.loc[:, feature_columns].iloc[[-1]]
