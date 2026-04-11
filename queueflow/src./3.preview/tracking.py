from __future__ import annotations

"""Detection and tracking adapters for queue-scene video.

Report linkage:
- Chapter 4.4.3: YOLO-based person detection and temporal tracking
- Chapter 4.5: track continuity as prerequisite for flow/speed metrics

Reference linkage used in report:
- [8]-[10] Ultralytics YOLO docs
- [12] Supervision ByteTrack docs
"""

from dataclasses import dataclass
from pathlib import Path

import numpy as np
import supervision as sv
from ultralytics import YOLO


@dataclass(frozen=True)
class Detections:
    xyxy: np.ndarray  # shape [N,4]
    confidence: np.ndarray  # shape [N]


@dataclass(frozen=True)
class Track:
    track_id: int
    xyxy: np.ndarray  # [4]


class YOLOv8PersonDetector:
    def __init__(self, model_name: str | Path = "yolov8n.pt", *, conf_threshold: float = 0.25) -> None:
        self.model = YOLO(str(model_name))
        self.conf_threshold = float(conf_threshold)

    def detect(self, image_bgr: np.ndarray) -> Detections:
        # Restrict to person class (cls == 0) to align with queue analytics scope.
        if image_bgr is None or image_bgr.size == 0:
            return Detections(xyxy=np.zeros((0, 4), dtype=np.float32), confidence=np.zeros((0,), dtype=np.float32))

        image_rgb = image_bgr[:, :, ::-1]
        results = self.model.predict(image_rgb, conf=self.conf_threshold, verbose=False)
        if not results:
            return Detections(xyxy=np.zeros((0, 4), dtype=np.float32), confidence=np.zeros((0,), dtype=np.float32))

        r0 = results[0]
        if r0.boxes is None or len(r0.boxes) == 0:
            return Detections(xyxy=np.zeros((0, 4), dtype=np.float32), confidence=np.zeros((0,), dtype=np.float32))

        boxes = r0.boxes
        xyxy = boxes.xyxy.cpu().numpy().astype(np.float32)
        conf = boxes.conf.cpu().numpy().astype(np.float32)
        cls = boxes.cls.cpu().numpy().astype(np.int32)

        mask = cls == 0
        return Detections(xyxy=xyxy[mask], confidence=conf[mask])


class ByteTrackTracker:
    def __init__(
        self,
        *,
        frame_rate: int = 30,
        track_activation_threshold: float = 0.25,
        lost_track_buffer: int = 30,
        minimum_matching_threshold: float = 0.8,
        minimum_consecutive_frames: int = 1,
    ) -> None:
        self._tracker = sv.ByteTrack(
            track_activation_threshold=track_activation_threshold,
            lost_track_buffer=lost_track_buffer,
            minimum_matching_threshold=minimum_matching_threshold,
            frame_rate=int(frame_rate),
            minimum_consecutive_frames=minimum_consecutive_frames,
        )

    def update(self, detections: Detections) -> list[Track]:
        # Stable track_id continuity across frames enables inflow/outflow and
        # movement-speed estimation in downstream metrics logic.
        if detections.xyxy.size == 0:
            _ = self._tracker.update_with_detections(
                sv.Detections(
                    xyxy=np.zeros((0, 4), dtype=np.float32),
                    confidence=np.zeros((0,), dtype=np.float32),
                    class_id=np.zeros((0,), dtype=np.int32),
                )
            )
            return []

        tracked = self._tracker.update_with_detections(
            sv.Detections(
                xyxy=detections.xyxy.astype(np.float32),
                confidence=detections.confidence.astype(np.float32),
                class_id=np.zeros((detections.xyxy.shape[0],), dtype=np.int32),
            )
        )
        if tracked.tracker_id is None:
            return []

        tracks: list[Track] = []
        for index in range(len(tracked)):
            tracker_id = tracked.tracker_id[index]
            if tracker_id is None:
                continue
            tracks.append(Track(track_id=int(tracker_id), xyxy=tracked.xyxy[index].astype(np.float32)))
        return tracks
