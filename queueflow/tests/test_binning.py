from __future__ import annotations

from timeseries.binning import bin_metrics_rows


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
