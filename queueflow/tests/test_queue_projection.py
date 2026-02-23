from __future__ import annotations

from forecast.queue_projection import project_queue
from forecast.rate_estimator import estimate_rates_from_windows


def test_estimate_rates_from_windows_basic():
    rows = [
        {"timestamp_end": 10.0, "inflow": 2.0, "outflow": 1.0},
        {"timestamp_end": 20.0, "inflow": 0.0, "outflow": 1.0},
    ]
    rate = estimate_rates_from_windows(rows, window_seconds=10, lookback_seconds=20)
    assert rate.window_used_seconds == 20
    assert abs(rate.lambda_in_per_s - (2.0 / 20.0)) < 1e-9
    assert abs(rate.mu_out_per_s - (2.0 / 20.0)) < 1e-9


def test_project_queue_clamps_non_negative():
    rows = project_queue(
        n0=1.0,
        lambda_in_per_s=0.0,
        mu_out_per_s=1.0,
        horizon_seconds=3,
        step_seconds=1,
    )
    assert len(rows) == 3
    assert rows[-1]["occupancy_pred"] == 0.0
