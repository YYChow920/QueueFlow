from __future__ import annotations


def moving_average_forecast(series: list[float], *, window: int, horizon: int) -> list[float]:
    if horizon <= 0:
        raise ValueError("horizon must be > 0")
    if window <= 0:
        raise ValueError("window must be > 0")
    if len(series) == 0:
        raise ValueError("series must be non-empty")

    w = min(window, len(series))
    level = sum(series[-w:]) / float(w)
    return [float(level)] * int(horizon)


def exp_smoothing_forecast(series: list[float], *, alpha: float, horizon: int) -> list[float]:
    """Single exponential smoothing (SES) level forecast.

    Level update: L_t = alpha*y_t + (1-alpha)*L_{t-1}
    Forecast: y_{t+h} = L_t
    """

    if horizon <= 0:
        raise ValueError("horizon must be > 0")
    if len(series) == 0:
        raise ValueError("series must be non-empty")
    if not (0.0 < float(alpha) <= 1.0):
        raise ValueError("alpha must be in (0, 1]")

    level = float(series[0])
    a = float(alpha)
    for y in series[1:]:
        level = a * float(y) + (1.0 - a) * level
    return [float(level)] * int(horizon)


def forecast_series(
    series: list[float],
    *,
    method: str,
    horizon: int,
    ma_window: int = 3,
    exp_alpha: float = 0.3,
) -> list[float]:
    m = method.strip().lower()
    if m in {"ma", "moving_average", "moving-average"}:
        return moving_average_forecast(series, window=ma_window, horizon=horizon)
    if m in {"ses", "exp", "exp_smoothing", "exponential_smoothing", "exponential-smoothing"}:
        return exp_smoothing_forecast(series, alpha=exp_alpha, horizon=horizon)
    raise ValueError(f"Unknown method: {method}")
