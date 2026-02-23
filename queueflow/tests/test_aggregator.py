from timeseries.aggregator import FrameMetrics, WindowAggregator


def test_window_aggregator_emits_windows() -> None:
    agg = WindowAggregator(window_seconds=10)

    out = []
    out += agg.add(FrameMetrics(timestamp_s=1.0, occupancy=1, inflow=1, outflow=0, avg_speed=2.0, stagnation_ratio=0.0))
    assert out == []

    # next window
    out += agg.add(FrameMetrics(timestamp_s=12.0, occupancy=3, inflow=0, outflow=1, avg_speed=4.0, stagnation_ratio=1.0))
    assert len(out) == 1
    row = out[0]
    assert row["timestamp_start"] == 0.0
    assert row["timestamp_end"] == 10.0
    assert row["inflow"] == 1
    assert row["outflow"] == 0

    # flush last partial window
    flushed = agg.flush()
    assert len(flushed) == 1
    assert flushed[0]["timestamp_start"] == 10.0
    assert flushed[0]["timestamp_end"] == 20.0
