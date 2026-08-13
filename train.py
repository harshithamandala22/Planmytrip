"""Train and compare Linear Regression, ARIMA, and LSTM.

Example: python train.py --ticker AAPL --start 2018-01-01
"""
from __future__ import annotations

import argparse
import json
import warnings

import joblib
import pandas as pd
from statsmodels.tsa.arima.model import ARIMA

from src.config import (
    DATA_DIR,
    DEFAULT_START,
    DEFAULT_TICKER,
    LSTM_EPOCHS,
    LSTM_PATIENCE,
    LSTM_WINDOW,
    MODEL_DIR,
    RANDOM_STATE,
    REPORT_DIR,
    TEST_FRACTION,
)
from src.data import download_stock_data, save_raw_data
from src.eda import create_eda_plots
from src.evaluate import metrics, plot_model_comparison, plot_predictions
from src.features import make_supervised_dataset
from src.models import rolling_arima_next_day_forecast, run_lstm, select_arima_order, tabular_models
from src.predict import artifact_paths

warnings.filterwarnings("ignore")


def ticker_prefix(ticker: str) -> str:
    return ticker.lower().replace(".", "_")


def main(ticker: str, start: str, end: str | None, epochs: int, skip_lstm: bool) -> None:
    print(f"Downloading {ticker.upper()} data...")
    raw = download_stock_data(ticker, start, end)
    save_raw_data(raw, ticker, DATA_DIR)
    create_eda_plots(raw, ticker.upper(), REPORT_DIR)

    data, feature_columns = make_supervised_dataset(raw)
    split = int(len(data) * (1 - TEST_FRACTION))
    train, test = data.iloc[:split], data.iloc[split:]
    x_train, y_train = train[feature_columns], train["Target"]
    x_test, y_test = test[feature_columns], test["Target"]
    close_test = test["Close"]
    predictions, scores = {}, []
    prefix = ticker_prefix(ticker)

    # Essential finance baseline: tomorrow's price equals today's close.
    baseline_forecast = close_test.to_numpy()
    predictions["Persistence Baseline"] = baseline_forecast
    scores.append({"Model": "Persistence Baseline", **metrics(y_test, baseline_forecast, close_test)})

    for name, model in tabular_models(RANDOM_STATE).items():
        model.fit(x_train, y_train)
        forecast = model.predict(x_test)
        predictions[name] = forecast
        scores.append({"Model": name, **metrics(y_test, forecast, close_test)})
        joblib.dump(model, MODEL_DIR / f"{prefix}_{name.lower().replace(' ', '_')}.joblib")

    # ARIMA: AIC order selection on train closes, then rolling 1-step next-day forecasts.
    print("Selecting ARIMA order by AIC (p=0–5, d=0–2, q=0–5)...")
    arima_order, arima_aic = select_arima_order(train["Close"])
    print(f"Selected ARIMA{arima_order} (AIC={arima_aic:.2f})")
    arima_forecast = rolling_arima_next_day_forecast(train["Close"], test["Close"], arima_order)
    predictions["ARIMA"] = arima_forecast
    scores.append({"Model": "ARIMA", **metrics(y_test, arima_forecast, close_test)})
    # Persist the final model fit on all supervised training closes for inspection.
    arima_final = ARIMA(train["Close"], order=arima_order).fit()
    joblib.dump(
        {"model": arima_final, "order": arima_order, "aic": arima_aic},
        MODEL_DIR / f"{prefix}_arima.joblib",
    )

    if not skip_lstm:
        print(f"Training LSTM (max epochs={epochs}, early stopping patience={LSTM_PATIENCE})...")
        lstm_forecast, lstm, scaler = run_lstm(
            raw["Close"],
            train.index,
            test.index,
            LSTM_WINDOW,
            epochs,
            LSTM_PATIENCE,
        )
        if len(lstm_forecast) != len(test):
            print("LSTM forecast could not be perfectly aligned; it was omitted from comparison.")
        else:
            predictions["LSTM"] = lstm_forecast
            scores.append({"Model": "LSTM", **metrics(y_test, lstm_forecast, close_test)})
            lstm.save(MODEL_DIR / f"{prefix}_lstm.keras")
            joblib.dump(scaler, MODEL_DIR / f"{prefix}_lstm_scaler.joblib")

    results = pd.DataFrame(scores).set_index("Model").sort_values("RMSE")
    results.to_csv(REPORT_DIR / "model_metrics.csv")

    # Save the strongest tabular model as the production artifact used by app.py.
    # ARIMA and LSTM remain in the comparison but need different inference paths.
    tabular_result_names = [name for name in tabular_models(RANDOM_STATE) if name in results.index]
    best_name = results.loc[tabular_result_names, "RMSE"].idxmin()
    best_model_path = MODEL_DIR / f"{prefix}_{best_name.lower().replace(' ', '_')}.joblib"
    production_path, metadata_path = artifact_paths(ticker)
    joblib.dump(joblib.load(best_model_path), production_path)
    metadata_path.write_text(
        json.dumps(
            {
                "ticker": ticker.upper(),
                "model": best_name,
                "features": feature_columns,
                "training_start": start,
                "rmse": float(results.loc[best_name, "RMSE"]),
                "directional_accuracy": float(results.loc[best_name, "Directional Accuracy (%)"]),
                "arima_order": list(arima_order),
            },
            indent=2,
        ),
        encoding="utf-8",
    )
    plot_predictions(test.index, y_test, predictions, REPORT_DIR / "prediction_comparison.png")
    plot_model_comparison(results, REPORT_DIR / "rmse_comparison.png")
    print("\nModel comparison (holdout / test set only):\n", results.round(4))
    print(f"\nSaved report charts and metrics in: {REPORT_DIR}")
    print(f"Live dashboard model: {best_name} ({production_path.name})")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Stock-price model comparison")
    parser.add_argument("--ticker", default=DEFAULT_TICKER, help="Yahoo Finance ticker, e.g. AAPL or RELIANCE.NS")
    parser.add_argument("--start", default=DEFAULT_START, help="Start date (YYYY-MM-DD)")
    parser.add_argument("--end", default=None, help="Optional end date (YYYY-MM-DD)")
    parser.add_argument("--epochs", type=int, default=LSTM_EPOCHS, help="Max LSTM training epochs (EarlyStopping may stop sooner)")
    parser.add_argument("--skip-lstm", action="store_true", help="Run faster without TensorFlow/LSTM")
    args = parser.parse_args()
    main(args.ticker, args.start, args.end, args.epochs, args.skip_lstm)
