from __future__ import annotations

from dataclasses import dataclass

import numpy as np

import supervision as sv

from vision.detector import Detections


@dataclass(frozen=True)
class Track:
    track_id: int
    xyxy: np.ndarray  # [4]


class MultiObjectTracker:
    def update(self, detections: Detections) -> list[Track]:
        raise NotImplementedError


class ByteTrackTracker(MultiObjectTracker):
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
        if detections.xyxy.size == 0:
            tracked = self._tracker.update_with_detections(
                sv.Detections(
                    xyxy=np.zeros((0, 4), dtype=np.float32),
                    confidence=np.zeros((0,), dtype=np.float32),
                    class_id=np.zeros((0,), dtype=np.int32),
                )
            )
            _ = tracked  # keep interface consistent
            return []

        sv_det = sv.Detections(
            xyxy=detections.xyxy.astype(np.float32),
            confidence=detections.confidence.astype(np.float32),
            class_id=np.zeros((detections.xyxy.shape[0],), dtype=np.int32),
        )

        tracked = self._tracker.update_with_detections(sv_det)
        if tracked.tracker_id is None:
            return []

        tracks: list[Track] = []
        for i in range(len(tracked)):
            tid = tracked.tracker_id[i]
            if tid is None:
                continue
            tracks.append(Track(track_id=int(tid), xyxy=tracked.xyxy[i].astype(np.float32)))
        return tracks
