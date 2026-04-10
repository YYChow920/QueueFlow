from __future__ import annotations

"""Combined core algorithm and geometry tests."""

from src.forecast.metrics_binning import bin_metrics_rows
from src.forecast.queue_projection import project_queue
from src.forecast.rate_estimator import estimate_rates_from_windows
from src.preview.line_counter import Line, crossed_line, line_side
from src.preview.roi import point_in_polygon
from src.preview.window_metrics import FrameMetrics, WindowAggregator


# --- test_aggregator.py ---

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


# P16.29 — track_ids_in_roi & unique_persons

def test_unique_persons_computed_from_track_ids() -> None:
    """unique_persons should be the union of all track_ids_in_roi in the window."""
    agg = WindowAggregator(window_seconds=10)

    out = []
    # Frame 1: IDs {1, 2}
    out += agg.add(FrameMetrics(
        timestamp_s=1.0, occupancy=2, inflow=0, outflow=0,
        avg_speed=0.0, stagnation_ratio=0.0,
        track_ids_in_roi=frozenset({1, 2}),
    ))
    # Frame 2: IDs {2, 3} — ID 2 overlaps with frame 1
    out += agg.add(FrameMetrics(
        timestamp_s=5.0, occupancy=2, inflow=0, outflow=0,
        avg_speed=0.0, stagnation_ratio=0.0,
        track_ids_in_roi=frozenset({2, 3}),
    ))
    assert out == []  # no window emitted yet

    # Force flush
    flushed = agg.flush()
    assert len(flushed) == 1
    assert flushed[0]["unique_persons"] == 3  # union {1, 2, 3}


def test_unique_persons_empty_track_ids() -> None:
    """No track_ids_in_roi → unique_persons == 0."""
    agg = WindowAggregator(window_seconds=10)
    agg.add(FrameMetrics(
        timestamp_s=1.0, occupancy=0, inflow=0, outflow=0,
        avg_speed=0.0, stagnation_ratio=0.0,
    ))
    flushed = agg.flush()
    assert len(flushed) == 1
    assert flushed[0]["unique_persons"] == 0


def test_unique_persons_across_windows() -> None:
    """Each window should track IDs independently."""
    agg = WindowAggregator(window_seconds=10)

    out = []
    # Window 1: IDs {10, 20}
    out += agg.add(FrameMetrics(
        timestamp_s=1.0, occupancy=2, inflow=0, outflow=0,
        avg_speed=0.0, stagnation_ratio=0.0,
        track_ids_in_roi=frozenset({10, 20}),
    ))
    # Window 2 trigger: IDs {30}
    out += agg.add(FrameMetrics(
        timestamp_s=12.0, occupancy=1, inflow=0, outflow=0,
        avg_speed=0.0, stagnation_ratio=0.0,
        track_ids_in_roi=frozenset({30}),
    ))
    assert len(out) == 1
    assert out[0]["unique_persons"] == 2  # window 1: {10, 20}

    flushed = agg.flush()
    assert len(flushed) == 1
    assert flushed[0]["unique_persons"] == 1  # window 2: {30}


# --- test_binning.py ---

def test_bin_metrics_rows_exact_alignment() -> None:
    rows = [
        {
            "timestamp_start": 0.0,
            "timestamp_end": 10.0,
            "occupancy": 2.0,
            "inflow": 4.0,
            "outflow": 1.0,
            "avg_speed": 3.0,
            "stagnation_ratio": 0.1,
        },
        {
            "timestamp_start": 10.0,
            "timestamp_end": 20.0,
            "occupancy": 4.0,
            "inflow": 2.0,
            "outflow": 3.0,
            "avg_speed": 1.0,
            "stagnation_ratio": 0.3,
        },
    ]

    binned = bin_metrics_rows(rows, bin_seconds=20)
    assert len(binned) == 1
    r = binned[0]

    assert r["timestamp_start"] == 0.0
    assert r["timestamp_end"] == 20.0
    # time-weighted means (equal durations)
    assert r["occupancy"] == 3.0
    assert r["avg_speed"] == 2.0
    assert r["stagnation_ratio"] == 0.2
    # sums (no fractional overlap)
    assert r["inflow"] == 6.0
    assert r["outflow"] == 4.0


def test_bin_metrics_rows_partial_overlap_allocates_proportionally() -> None:
    rows = [
        {
            "timestamp_start": 5.0,
            "timestamp_end": 15.0,
            "occupancy": 10.0,
            "inflow": 10.0,
            "outflow": 0.0,
            "avg_speed": 0.0,
            "stagnation_ratio": 0.0,
        }
    ]

    binned = bin_metrics_rows(rows, bin_seconds=10)
    assert len(binned) == 2

    r0, r1 = binned
    assert r0["timestamp_start"] == 0.0
    assert r0["timestamp_end"] == 10.0
    assert r1["timestamp_start"] == 10.0
    assert r1["timestamp_end"] == 20.0

    # Occupancy is constant in the source window; mean remains 10 in each overlapped bin
    assert r0["occupancy"] == 10.0
    assert r1["occupancy"] == 10.0

    # Inflow splits evenly: 5s overlap out of 10s window each => 0.5
    assert r0["inflow"] == 5.0
    assert r1["inflow"] == 5.0


# --- test_line_counter.py ---

def test_line_side_sign_changes() -> None:
    line = Line((0, 0), (10, 0))  # horizontal, y=0
    assert line_side(line, (5, 1)) != 0
    assert line_side(line, (5, -1)) != 0
    assert line_side(line, (5, 1)) == -line_side(line, (5, -1))


def test_crossed_line_any_direction() -> None:
    line = Line((0, 0), (10, 0))
    assert crossed_line(line, (5, -1), (5, 1), direction="ANY") is True
    assert crossed_line(line, (5, 1), (5, -1), direction="ANY") is True


def test_crossed_line_directional() -> None:
    line = Line((0, 0), (10, 0))
    assert crossed_line(line, (5, -1), (5, 1), direction="NEG_TO_POS") is True
    assert crossed_line(line, (5, 1), (5, -1), direction="NEG_TO_POS") is False
    assert crossed_line(line, (5, 1), (5, -1), direction="POS_TO_NEG") is True
    assert crossed_line(line, (5, -1), (5, 1), direction="POS_TO_NEG") is False


# --- test_queue_projection.py ---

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


# --- test_roi.py ---

def test_point_in_polygon_simple_square() -> None:
    square = [(0, 0), (10, 0), (10, 10), (0, 10)]
    assert point_in_polygon((5, 5), square) is True
    assert point_in_polygon((0.1, 0.1), square) is True
    assert point_in_polygon((10.1, 5), square) is False


def test_point_in_polygon_edge_is_inside() -> None:
    square = [(0, 0), (10, 0), (10, 10), (0, 10)]
    assert point_in_polygon((0, 5), square) is True
    assert point_in_polygon((10, 5), square) is True
