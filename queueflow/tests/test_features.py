from __future__ import annotations

import numpy as np

from timeseries.features import make_lag_features, recursive_forecast_last_window


def test_make_lag_features_shapes_and_values() -> None:
    series = [1.0, 2.0, 3.0, 4.0]
    X, y = make_lag_features(series, lags=2)
    assert X.shape == (2, 2)
    assert y.shape == (2,)

    # For t=2 => features [y1,y0] = [2,1], target y2=3
    assert np.allclose(X[0], [2.0, 1.0])
    assert y[0] == 3.0

    # For t=3 => features [y2,y1] = [3,2], target y3=4
    assert np.allclose(X[1], [3.0, 2.0])
    assert y[1] == 4.0


def test_recursive_forecast_last_window() -> None:
    series = [1.0, 2.0, 3.0]

    def predict_one_step(x):
        # return the most recent value
        return x[0]

    preds = recursive_forecast_last_window(series, lags=2, horizon=3, predict_one_step=predict_one_step)
    assert preds == [3.0, 3.0, 3.0]
