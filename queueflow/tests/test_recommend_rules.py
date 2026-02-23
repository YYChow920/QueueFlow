from __future__ import annotations

from recommend.rules import generate_recommendations


def test_persistence_trigger_emits_one_event() -> None:
    forecast_rows = [
        {"horizon_step": 1.0, "timestamp_end": 10.0, "occupancy_pred": 100.0, "inflow_pred": 10.0, "outflow_pred": 0.0},
        {"horizon_step": 2.0, "timestamp_end": 20.0, "occupancy_pred": 100.0, "inflow_pred": 10.0, "outflow_pred": 0.0},
        {"horizon_step": 3.0, "timestamp_end": 30.0, "occupancy_pred": 100.0, "inflow_pred": 10.0, "outflow_pred": 0.0},
    ]

    events = generate_recommendations(
        current_time_s=0.0,
        current_occupancy=50.0,
        current_stagnation_ratio=0.0,
        forecast_rows=forecast_rows,
        occupancy_high_threshold=90.0,
        net_inflow_threshold=5.0,
        stagnation_threshold=0.5,
        persistence_steps=2,
    )

    assert len(events) == 1
    assert events[0].trigger_type == "NET_INFLOW_IMBALANCE"
    assert events[0].horizon_step == 2


def test_stagnation_trigger_emits_immediate_event() -> None:
    events = generate_recommendations(
        current_time_s=123.0,
        current_occupancy=100.0,
        current_stagnation_ratio=0.9,
        forecast_rows=[],
        occupancy_high_threshold=90.0,
        net_inflow_threshold=5.0,
        stagnation_threshold=0.5,
        persistence_steps=2,
    )

    assert len(events) == 1
    assert events[0].trigger_type == "STAGNATION_HIGH"
    assert events[0].horizon_step == 0
