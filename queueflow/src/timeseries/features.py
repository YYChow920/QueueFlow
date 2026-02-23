from __future__ import annotations

import numpy as np


def make_lag_features(series: list[float], *, lags: int) -> tuple[np.ndarray, np.ndarray]:
    """Build a supervised (X, y) dataset for 1-step-ahead forecasting.

    X_t = [y_{t-1}, y_{t-2}, ..., y_{t-lags}]
    y_t = y_t

    Returns:
    - X shape: (n_samples, lags)
    - y shape: (n_samples,)

    Raises if insufficient data.
    """

    if lags <= 0:
        raise ValueError("lags must be > 0")
    if len(series) <= lags:
        raise ValueError("series too short for requested lags")

    y = np.asarray(series, dtype=float)
    n = y.shape[0]

    X = np.zeros((n - lags, lags), dtype=float)
    target = y[lags:]

    for i in range(lags, n):
        # take the previous `lags` values, most recent first
        X[i - lags, :] = y[i - lags : i][::-1]

    return X, target


def recursive_forecast_last_window(
    series: list[float], *, lags: int, horizon: int, predict_one_step
) -> list[float]:
    """Forecast horizon steps recursively using the last observed lag window."""

    if horizon <= 0:
        raise ValueError("horizon must be > 0")
    if len(series) < lags:
        raise ValueError("series too short for requested lags")

    history = [float(v) for v in series]
    preds: list[float] = []
    for _ in range(int(horizon)):
        x = history[-lags:][::-1]  # most recent first
        yhat = float(predict_one_step(x))
        preds.append(yhat)
        history.append(yhat)
    return preds
