from __future__ import annotations

import numpy as np

from timeseries.model_ridge import RidgeRegressor


def test_ridge_regressor_learns_simple_linear_relation() -> None:
    # y = 2*x + 1
    X = np.array([[0.0], [1.0], [2.0], [3.0]])
    y = np.array([1.0, 3.0, 5.0, 7.0])

    m = RidgeRegressor(alpha=0.0).fit(X, y)
    assert abs(m.predict_one([4.0]) - 9.0) < 1e-6
