from __future__ import annotations

import math
from dataclasses import dataclass


@dataclass(frozen=True)
class ErrorMetrics:
    mae: float
    rmse: float
    mape_excluding_gt_zero: float | None


def compute_error_metrics(y_true: list[float], y_pred: list[float]) -> ErrorMetrics:
    if len(y_true) != len(y_pred):
        raise ValueError("y_true and y_pred must have the same length")
    if not y_true:
        raise ValueError("y_true must be non-empty")

    abs_err = [abs(a - b) for a, b in zip(y_true, y_pred)]
    sq_err = [(a - b) ** 2 for a, b in zip(y_true, y_pred)]

    mae = sum(abs_err) / len(abs_err)
    rmse = math.sqrt(sum(sq_err) / len(sq_err))

    apes: list[float] = []
    for yt, ae in zip(y_true, abs_err):
        if yt != 0:
            apes.append(ae / abs(yt))

    mape = (sum(apes) / len(apes)) if apes else None
    return ErrorMetrics(mae=float(mae), rmse=float(rmse), mape_excluding_gt_zero=mape)


def walk_forward_backtest(
    series: list[float],
    *,
    timestamps_end: list[float] | None,
    horizon: int,
    min_train_size: int,
    forecaster,
) -> tuple[list[dict[str, float]], ErrorMetrics | None]:
    """Walk-forward backtest.

    Returns (details_rows, metrics) where details_rows contains one row per
    (origin, horizon_step) prediction.

    If there isn't enough data to evaluate, returns ([], None).
    """

    if horizon <= 0:
        raise ValueError("horizon must be > 0")
    if min_train_size <= 0:
        raise ValueError("min_train_size must be > 0")

    n = len(series)
    if n < (min_train_size + horizon):
        return ([], None)

    if timestamps_end is not None and len(timestamps_end) != n:
        raise ValueError("timestamps_end must match series length")

    details: list[dict[str, float]] = []
    y_true_all: list[float] = []
    y_pred_all: list[float] = []

    last_origin = n - horizon - 1
    for origin_idx in range(min_train_size - 1, last_origin + 1):
        train = series[: origin_idx + 1]
        preds = forecaster(train, horizon)
        if len(preds) != horizon:
            raise ValueError("forecaster must return exactly `horizon` predictions")

        for h in range(1, horizon + 1):
            target_idx = origin_idx + h
            yt = float(series[target_idx])
            yp = float(preds[h - 1])

            origin_t = float(timestamps_end[origin_idx]) if timestamps_end is not None else float(origin_idx)
            target_t = float(timestamps_end[target_idx]) if timestamps_end is not None else float(target_idx)

            abs_e = abs(yt - yp)
            details.append(
                {
                    "origin_index": float(origin_idx),
                    "origin_time_end": float(origin_t),
                    "horizon_step": float(h),
                    "target_index": float(target_idx),
                    "target_time_end": float(target_t),
                    "y_true": yt,
                    "y_pred": yp,
                    "abs_error": float(abs_e),
                }
            )
            y_true_all.append(yt)
            y_pred_all.append(yp)

    return (details, compute_error_metrics(y_true_all, y_pred_all))
