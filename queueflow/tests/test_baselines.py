from __future__ import annotations

from timeseries.baselines import exp_smoothing_forecast, moving_average_forecast


def test_moving_average_forecast_uses_last_window_mean() -> None:
    series = [1.0, 2.0, 3.0, 10.0]
    pred = moving_average_forecast(series, window=2, horizon=3)
    assert pred == [6.5, 6.5, 6.5]


def test_exp_smoothing_forecast_alpha_1_tracks_last_value() -> None:
    series = [1.0, 2.0, 3.0]
    pred = exp_smoothing_forecast(series, alpha=1.0, horizon=2)
    assert pred == [3.0, 3.0]
