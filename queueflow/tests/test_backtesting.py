from __future__ import annotations

from timeseries.backtesting import compute_error_metrics, walk_forward_backtest


def test_compute_error_metrics_mape_excludes_zero_gt() -> None:
    m = compute_error_metrics([0.0, 10.0], [5.0, 8.0])
    assert m.mae == 3.5
    # MAPE only uses the second point: |10-8|/10 = 0.2
    assert m.mape_excluding_gt_zero == 0.2


def test_walk_forward_backtest_basic() -> None:
    series = [1.0, 2.0, 3.0, 4.0]

    def forecaster(train: list[float], horizon: int) -> list[float]:
        # predict last value
        return [train[-1]] * horizon

    details, metrics = walk_forward_backtest(
        series,
        timestamps_end=[10.0, 20.0, 30.0, 40.0],
        horizon=1,
        min_train_size=2,
        forecaster=forecaster,
    )

    assert metrics is not None
    # Origins at idx=1,2 => two predictions
    assert len(details) == 2
    assert metrics.mae == 1.0
