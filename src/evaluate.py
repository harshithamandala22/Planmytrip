"""Evaluation and plotting helpers shared by all models."""
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score


def directional_accuracy(y_true, y_pred, close) -> float:
    """Percentage of days where predicted price direction matches actual direction.

    Actual movement  = sign(Target - Close)
    Predicted movement = sign(Prediction - Close)
    """
    y_true = np.asarray(y_true, dtype=float)
    y_pred = np.asarray(y_pred, dtype=float)
    close = np.asarray(close, dtype=float)
    actual_dir = np.sign(y_true - close)
    pred_dir = np.sign(y_pred - close)
    return float(np.mean(actual_dir == pred_dir) * 100)


def metrics(y_true, y_pred, close=None) -> dict[str, float]:
    """Holdout metrics shared by every model in the comparison table."""
    y_true, y_pred = np.asarray(y_true, dtype=float), np.asarray(y_pred, dtype=float)
    result = {
        "MAE": mean_absolute_error(y_true, y_pred),
        "RMSE": mean_squared_error(y_true, y_pred) ** 0.5,
        "MAPE (%)": float(np.mean(np.abs((y_true - y_pred) / y_true)) * 100),
        "R2": r2_score(y_true, y_pred),
    }
    if close is not None:
        result["Directional Accuracy (%)"] = directional_accuracy(y_true, y_pred, close)
    return result


def plot_predictions(dates, actual, predictions: dict[str, np.ndarray], output_path) -> None:
    plt.figure(figsize=(14, 6))
    plt.plot(dates, actual, label="Actual", color="black", linewidth=2)
    for name, values in predictions.items():
        plt.plot(dates, values, label=name, alpha=0.85)
    plt.title("Next-Day Closing Price: Actual vs Predicted")
    plt.xlabel("Date")
    plt.ylabel("Price")
    plt.legend()
    plt.tight_layout()
    plt.savefig(output_path, dpi=160)
    plt.close()


def plot_model_comparison(results: pd.DataFrame, output_path) -> None:
    plt.figure(figsize=(10, 5))
    sns.barplot(data=results.reset_index(), x="Model", y="RMSE", hue="Model", legend=False, palette="viridis")
    plt.title("Model Comparison (Lower RMSE is Better)")
    plt.xticks(rotation=20)
    plt.tight_layout()
    plt.savefig(output_path, dpi=160)
    plt.close()


def plot_walk_forward_rmse(fold_results: pd.DataFrame, output_path) -> None:
    """Line plot of RMSE per expanding-window fold, one line per model.

    Lets you see at a glance whether a model's ranking is stable across time
    periods or whether it only won on one lucky split.
    """
    plt.figure(figsize=(10, 6))
    for name, group in fold_results.groupby("Model"):
        group_sorted = group.sort_values("Fold")
        plt.plot(group_sorted["Fold"], group_sorted["RMSE"], marker="o", label=name)
    plt.xlabel("Fold (expanding window, chronological)")
    plt.ylabel("RMSE")
    plt.title("Walk-Forward RMSE by Fold")
    plt.legend()
    plt.tight_layout()
    plt.savefig(output_path, dpi=160)
    plt.close()


