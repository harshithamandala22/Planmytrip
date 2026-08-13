"""Forecasting model factories, LSTM sequence helpers, and ARIMA order search.

Shared by both ``train.py`` (single chronological split) and ``walk_forward.py``
(expanding-window cross-validation) so the two entry points never drift apart.
"""
from __future__ import annotations

import itertools

import numpy as np
import pandas as pd
from sklearn.linear_model import LinearRegression
from sklearn.preprocessing import MinMaxScaler
from statsmodels.tsa.arima.model import ARIMA

from src.config import ARIMA_D_RANGE, ARIMA_P_RANGE, ARIMA_Q_RANGE


def tabular_models(random_state: int = 42) -> dict:
    return {
        "Linear Regression": LinearRegression(),
    }


def make_sequences(values: np.ndarray, window: int) -> tuple[np.ndarray, np.ndarray]:
    """Build next-day sequences from a scaled close-price series.

    For each time t (0-indexed within ``values``):
      X[t] = closes[t - window + 1 : t + 1]   # window ending on day t (inclusive)
      y[t] = closes[t + 1]                    # next day's close

    Only uses information available at the end of day t to predict day t+1.
    """
    values = np.asarray(values, dtype=float).reshape(-1)
    if len(values) <= window:
        return np.empty((0, window, 1)), np.empty((0, 1))

    x, y = [], []
    for t in range(window - 1, len(values) - 1):
        x.append(values[t - window + 1 : t + 1])
        y.append(values[t + 1])
    x_arr = np.asarray(x, dtype=float).reshape(-1, window, 1)
    y_arr = np.asarray(y, dtype=float).reshape(-1, 1)
    return x_arr, y_arr


def build_lstm(window: int):
    """Build a small LSTM suitable for a college project and a CPU machine."""
    from tensorflow.keras import Sequential
    from tensorflow.keras.layers import LSTM, Dense, Dropout

    model = Sequential(
        [
            LSTM(48, input_shape=(window, 1)),
            Dropout(0.15),
            Dense(24, activation="relu"),
            Dense(1),
        ]
    )
    model.compile(optimizer="adam", loss="mse")
    return model


def early_stopping(patience: int = 8):
    """Stop when validation loss stalls; restore the best weights seen."""
    from tensorflow.keras.callbacks import EarlyStopping

    return EarlyStopping(
        monitor="val_loss",
        patience=patience,
        restore_best_weights=True,
        verbose=0,
    )


def select_arima_order(
    series: pd.Series,
    p_range=ARIMA_P_RANGE,
    d_range=ARIMA_D_RANGE,
    q_range=ARIMA_Q_RANGE,
) -> tuple[tuple[int, int, int], float]:
    """Choose ARIMA(p,d,q) by minimizing AIC over a bounded grid.

    Default search space: p=0-5, d=0-2, q=0-5. Failed fits are skipped so a
    single non-convergent order cannot abort training.
    """
    best_order = (1, 1, 0)
    best_aic = float("inf")
    for p, d, q in itertools.product(p_range, d_range, q_range):
        try:
            fitted = ARIMA(series, order=(p, d, q)).fit()
            if fitted.aic < best_aic:
                best_aic = float(fitted.aic)
                best_order = (p, d, q)
        except Exception:
            continue
    if not np.isfinite(best_aic):
        raise RuntimeError("ARIMA order search failed for every (p,d,q) candidate.")
    return best_order, best_aic


def rolling_arima_next_day_forecast(
    train_close: pd.Series,
    test_close: pd.Series,
    order: tuple[int, int, int],
) -> np.ndarray:
    """One-step-ahead next-day forecasts aligned with supervised Target.

    For each test date t (with Close[t] known at end of day):
      history := closes through Close[t]
      prediction := forecast of Close[t + 1]  (== Target[t])

    Uses ``append(..., refit=False)`` so the order stays fixed and runtime stays
    reasonable on a CPU machine.
    """
    result = ARIMA(train_close, order=order).fit()
    predictions: list[float] = []
    current = result
    for close_value in test_close.to_numpy():
        current = current.append(np.asarray([close_value]), refit=False)
        predictions.append(float(np.asarray(current.forecast(1)).ravel()[0]))
    return np.asarray(predictions, dtype=float)


def run_lstm(
    close: pd.Series,
    train_index: pd.Index,
    test_index: pd.Index,
    window: int,
    epochs: int,
    patience: int,
):
    """Fit LSTM for next-day close and return predictions aligned to ``test_index``.

    - Scaler is fit on training closes only (no test leakage).
    - Sequences predict Close[t + 1] from a window ending on day t.
    - EarlyStopping restores the best validation weights.
    """
    # Use all closes through the last supervised training date (includes indicator
    # warm-up history). Nothing on or after the first test date enters the scaler/fit.
    train_close = close.loc[close.index <= train_index[-1]].to_numpy(dtype=float).reshape(-1, 1)
    scaler = MinMaxScaler()
    train_scaled = scaler.fit_transform(train_close)
    x_train, y_train = make_sequences(train_scaled, window)
    if len(x_train) == 0:
        raise ValueError("Not enough training history to build LSTM sequences.")

    model = build_lstm(window)
    model.fit(
        x_train,
        y_train,
        epochs=epochs,
        batch_size=32,
        validation_split=0.1,
        callbacks=[early_stopping(patience)],
        verbose=0,
        shuffle=False,
    )

    # Build one next-day sequence per supervised test date (window ends on that date).
    scaled_close = pd.Series(
        scaler.transform(close.to_numpy(dtype=float).reshape(-1, 1)).ravel(),
        index=close.index,
    )
    x_test = []
    for date in test_index:
        loc = close.index.get_loc(date)
        if isinstance(loc, slice) or not np.isscalar(loc):
            raise ValueError(f"Ambiguous index location for LSTM date {date}.")
        loc = int(loc)
        if loc - window + 1 < 0:
            raise ValueError("Insufficient history before the first test date for LSTM.")
        window_values = scaled_close.iloc[loc - window + 1 : loc + 1].to_numpy(dtype=float)
        x_test.append(window_values)
    x_test_arr = np.asarray(x_test, dtype=float).reshape(-1, window, 1)

    predicted_scaled = model.predict(x_test_arr, verbose=0)
    predicted = scaler.inverse_transform(predicted_scaled).ravel()
    return predicted, model, scaler
