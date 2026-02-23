from __future__ import annotations

import numpy as np


class RidgeRegressor:
    def __init__(self, *, alpha: float = 1.0) -> None:
        if float(alpha) < 0:
            raise ValueError("alpha must be >= 0")
        self.alpha = float(alpha)
        self.coef_: np.ndarray | None = None
        self.intercept_: float | None = None

    def fit(self, X: np.ndarray, y: np.ndarray) -> "RidgeRegressor":
        X = np.asarray(X, dtype=float)
        y = np.asarray(y, dtype=float).reshape(-1)
        if X.ndim != 2:
            raise ValueError("X must be 2D")
        if y.ndim != 1:
            raise ValueError("y must be 1D")
        if X.shape[0] != y.shape[0]:
            raise ValueError("X and y must have same number of rows")
        if X.shape[0] == 0:
            raise ValueError("empty training set")

        # Add bias column
        ones = np.ones((X.shape[0], 1), dtype=float)
        Xb = np.concatenate([ones, X], axis=1)

        # Closed-form ridge: w = (X^T X + alpha*I)^-1 X^T y
        XtX = Xb.T @ Xb
        reg = np.eye(XtX.shape[0], dtype=float)
        reg[0, 0] = 0.0  # do not regularize intercept
        XtX_reg = XtX + self.alpha * reg

        w = np.linalg.solve(XtX_reg, Xb.T @ y)
        self.intercept_ = float(w[0])
        self.coef_ = w[1:].astype(float)
        return self

    def predict_one(self, x: list[float] | np.ndarray) -> float:
        if self.coef_ is None or self.intercept_ is None:
            raise ValueError("Model is not fitted")
        xv = np.asarray(x, dtype=float).reshape(-1)
        if xv.shape[0] != self.coef_.shape[0]:
            raise ValueError("x has wrong number of features")
        return float(self.intercept_ + float(self.coef_ @ xv))
