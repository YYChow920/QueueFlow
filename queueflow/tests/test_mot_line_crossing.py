from __future__ import annotations

from mot.mot_queue_metrics import TrackBox, compute_queueflow_like_metrics


def test_midline_crossing_counts_inflow() -> None:
    # W=100 => midline x=50. Object centroid crosses from 40->60.
    boxes_by_frame = {
        1: [TrackBox(frame=1, track_id=1, x=30, y=0, w=20, h=10)],  # cx=40
        2: [TrackBox(frame=2, track_id=1, x=50, y=0, w=20, h=10)],  # cx=60
    }

    rows = compute_queueflow_like_metrics(
        boxes_by_frame=boxes_by_frame,
        fps=10,
        seq_length=2,
        frame_width=100,
        frame_height=100,
        direction="NEG_TO_POS",
    )

    assert rows[0]["inflow"] == 0.0
    assert rows[1]["inflow"] == 1.0
    assert rows[1]["outflow"] == 0.0


def test_oscillation_counts_only_on_sign_change_events() -> None:
    boxes_by_frame = {
        1: [TrackBox(frame=1, track_id=1, x=0, y=0, w=10, h=10)],   # cx=5 (neg)
        2: [TrackBox(frame=2, track_id=1, x=90, y=0, w=10, h=10)],  # cx=95 (pos) inflow
        3: [TrackBox(frame=3, track_id=1, x=0, y=0, w=10, h=10)],   # cx=5 (neg) outflow
        4: [TrackBox(frame=4, track_id=1, x=90, y=0, w=10, h=10)],  # cx=95 (pos) inflow
    }

    rows = compute_queueflow_like_metrics(
        boxes_by_frame=boxes_by_frame,
        fps=10,
        seq_length=4,
        frame_width=100,
        frame_height=100,
        direction="NEG_TO_POS",
    )

    inflows = [r["inflow"] for r in rows]
    outflows = [r["outflow"] for r in rows]
    assert inflows == [0.0, 1.0, 0.0, 1.0]
    assert outflows == [0.0, 0.0, 1.0, 0.0]


def test_missing_frame_does_not_create_false_crossing() -> None:
    # Missing frame 2 should prevent a crossing count at frame 3.
    boxes_by_frame = {
        1: [TrackBox(frame=1, track_id=1, x=0, y=0, w=10, h=10)],   # neg
        3: [TrackBox(frame=3, track_id=1, x=90, y=0, w=10, h=10)],  # pos
    }

    rows = compute_queueflow_like_metrics(
        boxes_by_frame=boxes_by_frame,
        fps=10,
        seq_length=3,
        frame_width=100,
        frame_height=100,
        direction="NEG_TO_POS",
    )

    assert rows[2]["inflow"] == 0.0
    assert rows[2]["outflow"] == 0.0
