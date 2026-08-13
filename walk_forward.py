"""Walk-forward (expanding-window) validation across all models.

A single chronological 80/20 split (as used by ``train.py``) only tells you how
models compare on one slice of market history. This script repeats the
train/test comparison across several expanding-window folds and reports
mean +/- std metrics per model, so you can tell whether a result generalizes
or was a lucky split. It does not touch the production model used by app.py;
it is purely an additional validation report.

Example: python walk_forward.py --ticker HONAUT.NS --start 2018-01-01 --n-splits 5
"""
from __future__ import annotations

import argparse
import warnings

import pandas as pd

from src.config import DEFAULT_START, DEFAULT_TICKER, LSTM_EPOCHS, LSTM_PATIENCE, LSTM_WINDOW, RANDOM_STATE, REPORT_DIR
from src.data import download_stock_data
from src.evaluate import metrics, plot_walk_forward_rmse
from src.features import make_supervised_dataset
from src.models import rolling_arima_next_day_forecast, run_lstm, select_arima_order, tabular_models
from src.validation import Fold, expanding_window_splits

warnings.filterwarnings("ignore")


def run_fold(fold: Fold, data: pd.DataFrame, feature_columns: list[str], include_lstm: bool, epochs: int) -> list[dict]:
    """Train every model on one expanding-window fold and score it on that fold's test block."""
    train, test = data.iloc[fold.train_idx], data.iloc[fold.test_idx]
    x_train, y_train = train[feature_columns], train["Target"]
    x_test, y_test = test[feature_columns], test["Target"]
    close_test = test["Close"]
    rows: list[dict] = []

    baseline_forecast = close_test.to_numpy()
    rows.append({"Fold": fold.fold, "Model": "Persistence Baseline", **metrics(y_test, baseline_forecast, close_test)})

    for name, model in tabular_models(RANDOM_STATE).items():
        model.fit(x_train, y_train)
        forecast = model.predict(x_test)
        rows.append({"Fold": fold.fold, "Model": name, **metrics(y_test, forecast, close_test)})

    # Fresh AIC search per fold: the best order can legitimately shift as more
    # history becomes available, so reusing one global order would be unfair.
    order, aic = select_arima_order(train["Close"])
    arima_forecast = rolling_arima_next_day_forecast(train["Close"], test["Close"], order)
    rows.append(
        {
            "Fold": fold.fold,
            "Model": "ARIMA",
            **metrics(y_test, arima_forecast, close_test),
            "ARIMA_Order": str(order),
            "ARIMA_AIC": aic,
        }
    )

    if include_lstm:
        lstm_forecast, _, _ = run_lstm(data["Close"], train.index, test.index, LSTM_WINDOW, epochs, LSTM_PATIENCE)
        if len(lstm_forecast) == len(test):
            rows.append({"Fold": fold.fold, "Model": "LSTM", **metrics(y_test, lstm_forecast, close_test)})
        else:
            print(f"  Fold {fold.fold}: LSTM forecast could not be aligned; skipped for this fold.")

    return rows


def main(
    ticker: str,
    start: str,
    end: str | None,
    n_splits: int,
    min_train_fraction: float,
    include_lstm: bool,
    epochs: int,
) -> None:
    print(f"Downloading {ticker.upper()} data...")
    raw = download_stock_data(ticker, start, end)
    data, feature_columns = make_supervised_dataset(raw)

    folds = expanding_window_splits(len(data), n_splits=n_splits, min_train_fraction=min_train_fraction)
    print(
        f"Running {len(folds)} expanding-window folds on {len(data)} supervised rows "
        f"(initial training window ~{min_train_fraction:.0%})."
    )
    if include_lstm:
        print("LSTM is enabled per fold: this is slow (a full model is retrained for every fold).")

    all_rows: list[dict] = []
    for fold in folds:
        train_dates, test_dates = data.index[fold.train_idx], data.index[fold.test_idx]
        print(
            f"\nFold {fold.fold}: train {train_dates[0].date()} -> {train_dates[-1].date()} "
            f"({len(fold.train_idx)} rows) | test {test_dates[0].date()} -> {test_dates[-1].date()} "
            f"({len(fold.test_idx)} rows)"
        )
        all_rows.extend(run_fold(fold, data, feature_columns, include_lstm, epochs))

    fold_df = pd.DataFrame(all_rows)
    fold_df.to_csv(REPORT_DIR / "walk_forward_folds.csv", index=False)

    metric_cols = ["MAE", "RMSE", "MAPE (%)", "R2", "Directional Accuracy (%)"]
    summary = fold_df.groupby("Model")[metric_cols].agg(["mean", "std"])
    summary.columns = [f"{metric}_{stat}" for metric, stat in summary.columns]
    summary = summary.sort_values("RMSE_mean")
    summary.to_csv(REPORT_DIR / "walk_forward_summary.csv")

    plot_walk_forward_rmse(fold_df, REPORT_DIR / "walk_forward_rmse.png")

    print("\nWalk-forward summary (mean +/- std across folds, sorted by RMSE):\n")
    print(summary.round(4))
    print(f"\nPer-fold detail: {REPORT_DIR / 'walk_forward_folds.csv'}")
    print(f"Summary table:   {REPORT_DIR / 'walk_forward_summary.csv'}")
    print(f"RMSE-by-fold chart: {REPORT_DIR / 'walk_forward_rmse.png'}")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Walk-forward (expanding-window) model validation")
    parser.add_argument("--ticker", default=DEFAULT_TICKER, help="Yahoo Finance ticker, e.g. AAPL or RELIANCE.NS")
    parser.add_argument("--start", default=DEFAULT_START, help="Start date (YYYY-MM-DD)")
    parser.add_argument("--end", default=None, help="Optional end date (YYYY-MM-DD)")
    parser.add_argument("--n-splits", type=int, default=5, help="Number of expanding-window folds")
    parser.add_argument(
        "--min-train-fraction",
        type=float,
        default=0.5,
        help="Fraction of data used as the initial training window before fold 0",
    )
    parser.add_argument(
        "--include-lstm",
        action="store_true",
        help="Also retrain a fresh LSTM per fold (slow: multiplies LSTM cost by --n-splits)",
    )
    parser.add_argument("--epochs", type=int, default=LSTM_EPOCHS, help="Max LSTM epochs per fold when --include-lstm is set")
    args = parser.parse_args()
    main(args.ticker, args.start, args.end, args.n_splits, args.min_train_fraction, args.include_lstm, args.epochs)
