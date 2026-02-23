from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Iterator

import cv2
import numpy as np


@dataclass(frozen=True)
class VideoFrame:
    frame_index: int
    timestamp_s: float
    image_bgr: np.ndarray


class VideoReader:
    def __init__(
        self,
        video_path: str | Path,
        *,
        sample_fps: float,
        resize_width: int | None = None,
    ) -> None:
        self.video_path = Path(video_path)
        self.sample_fps = float(sample_fps)
        if self.sample_fps <= 0:
            raise ValueError("sample_fps must be > 0")
        self.resize_width = int(resize_width) if resize_width is not None else None
        if self.resize_width is not None and self.resize_width <= 0:
            raise ValueError("resize_width must be > 0")

        self._cap = cv2.VideoCapture(str(self.video_path))
        if not self._cap.isOpened():
            raise FileNotFoundError(f"Failed to open video: {self.video_path}")

        fps = float(self._cap.get(cv2.CAP_PROP_FPS) or 0.0)
        self.video_fps = fps if fps > 0 else 30.0
        self._sample_every_n = max(1, int(round(self.video_fps / self.sample_fps)))

    def __iter__(self) -> Iterator[VideoFrame]:
        frame_index = 0
        try:
            while True:
                ok, frame = self._cap.read()
                if not ok:
                    break

                if frame_index % self._sample_every_n != 0:
                    frame_index += 1
                    continue

                if self.resize_width is not None:
                    h, w = frame.shape[:2]
                    if w != self.resize_width:
                        scale = self.resize_width / float(w)
                        new_h = max(1, int(round(h * scale)))
                        frame = cv2.resize(frame, (self.resize_width, new_h), interpolation=cv2.INTER_LINEAR)

                timestamp_s = frame_index / self.video_fps
                yield VideoFrame(frame_index=frame_index, timestamp_s=timestamp_s, image_bgr=frame)
                frame_index += 1
        finally:
            self._cap.release()
