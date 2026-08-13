"""Load a saved daily model and make a next-trading-day forecast."""
import json
from pathlib import Path
import joblib
import pandas as pd

from src.config import MODEL_DIR, REPORT_DIR
from src.data import download_stock_data
from src.features import make_prediction_features


def artifact_paths(ticker: str) -> tuple[Path, Path]:
    prefix = ticker.lower().replace(".", "_")
    return MODEL_DIR / f"{prefix}_best_model.joblib", MODEL_DIR / f"{prefix}_model_metadata.json"


def predict_next_day(ticker: str) -> dict:
    """Forecast from the latest completed daily bar; no intraday data is invented."""
    model_path, metadata_path = artifact_paths(ticker)
    if not model_path.exists() or not metadata_path.exists():
        raise FileNotFoundError(
            f"No saved production model for {ticker}. Run: python train.py --ticker {ticker} --start 2018-01-01"
        )
    metadata = json.loads(metadata_path.read_text(encoding="utf-8"))
    raw = download_stock_data(ticker, metadata["training_start"])
    features = make_prediction_features(raw, metadata["features"])
    model = joblib.load(model_path)
    forecast = float(model.predict(features)[0])
    latest_close = float(raw["Close"].iloc[-1])
    return {
        "ticker": ticker.upper(),
        "model": metadata["model"],
        "forecast": forecast,
        "last_close": latest_close,
        "change": forecast - latest_close,
        "change_pct": ((forecast - latest_close) / latest_close) * 100,
        "historical_rmse": metadata["rmse"],
        "as_of": pd.Timestamp(raw.index[-1]),
    }
