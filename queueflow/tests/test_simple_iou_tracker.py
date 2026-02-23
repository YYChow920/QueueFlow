from __future__ import annotations

from mot.simple_iou_tracker import Detection, SimpleIoUTracker


def test_tracker_keeps_id_for_consistent_motion() -> None:
    trk = SimpleIoUTracker(min_iou=0.1, max_age=30)

    out1 = trk.update(frame=1, detections=[Detection(frame=1, x=0, y=0, w=10, h=10, conf=0.9)])
    assert len(out1) == 1
    tid = out1[0].track_id

    out2 = trk.update(frame=2, detections=[Detection(frame=2, x=1, y=0, w=10, h=10, conf=0.9)])
    assert len(out2) == 1
    assert out2[0].track_id == tid


def test_tracker_creates_new_id_when_iou_too_low() -> None:
    trk = SimpleIoUTracker(min_iou=0.9, max_age=30)

    out1 = trk.update(frame=1, detections=[Detection(frame=1, x=0, y=0, w=10, h=10, conf=0.9)])
    tid1 = out1[0].track_id

    out2 = trk.update(frame=2, detections=[Detection(frame=2, x=100, y=100, w=10, h=10, conf=0.9)])
    tid2 = out2[0].track_id

    assert tid2 != tid1
