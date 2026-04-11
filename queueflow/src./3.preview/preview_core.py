from __future__ import annotations

"""Preview-layer geometry and time-window utilities.

Report linkage:
- Chapter 4.4: frame sampling, ROI, line-crossing interpretation
- Chapter 4.5: windowed queue metrics preparation

Reference linkage used in report:
- [1] Python standard library docs
- [11] OpenCV docs
"""

import math
from dataclasses import dataclass
from dataclasses import field
from pathlib import Path
from typing import Iterator
from typing import Sequence

import cv2
import numpy as np


@dataclass(frozen=True)
class VideoFrame:
    frame_index: int
    timestamp_s: float
    image_bgr: np.ndarray


class VideoReader(Iterator[VideoFrame]):
    """Iterate over sampled video frames with timestamps used by QueueFlow."""

    def __init__(
        self,
        video_path: str | Path,
        *,
        sample_fps: float,
        resize_width: int | None = None,
    ) -> None:
        self.video_path = Path(video_path).expanduser().resolve()
        if not self.video_path.exists():
            raise FileNotFoundError(f"Video not found: {self.video_path}")
        if sample_fps <= 0:
            raise ValueError("sample_fps must be > 0")
        if resize_width is not None and resize_width <= 0:
            raise ValueError("resize_width must be > 0")

        self.sample_fps = float(sample_fps)
        self.resize_width = resize_width
        self._cap = cv2.VideoCapture(str(self.video_path))
        if not self._cap.isOpened():
            raise RuntimeError(f"Could not open video: {self.video_path}")

        native_fps = float(self._cap.get(cv2.CAP_PROP_FPS) or 0.0)
        self.video_fps = native_fps if native_fps > 0 else self.sample_fps
        self._next_emit_time_s = 0.0
        self._frame_index = -1

    def __iter__(self) -> VideoReader:
        return self

    def __next__(self) -> VideoFrame:
        # Emit frames at sample_fps while preserving video-time continuity.
        while True:
            ok, frame = self._cap.read()
            if not ok:
                self.close()
                raise StopIteration

            self._frame_index += 1
            timestamp_s = self._frame_index / self.video_fps if self.video_fps > 0 else 0.0
            if timestamp_s + 1e-9 < self._next_emit_time_s:
                continue

            self._next_emit_time_s += 1.0 / self.sample_fps
            if self.resize_width is not None and frame.shape[1] != self.resize_width:
                scale = self.resize_width / float(frame.shape[1])
                resize_height = max(1, int(round(frame.shape[0] * scale)))
                frame = cv2.resize(frame, (self.resize_width, resize_height), interpolation=cv2.INTER_AREA)

            return VideoFrame(frame_index=self._frame_index, timestamp_s=timestamp_s, image_bgr=frame)

    def close(self) -> None:
        if self._cap is not None:
            self._cap.release()
            self._cap = None

    def __enter__(self) -> VideoReader:
        return self

    def __exit__(self, exc_type, exc, tb) -> None:
        self.close()


@dataclass(frozen=True)
class Line:
    p1: tuple[float, float]
    p2: tuple[float, float]


def line_side(line: Line, point: tuple[float, float]) -> float:
    (x1, y1), (x2, y2) = line.p1, line.p2
    x, y = point
    return (x2 - x1) * (y - y1) - (y2 - y1) * (x - x1)


def crossed_line(
    line: Line,
    prev_point: tuple[float, float],
    curr_point: tuple[float, float],
    *,
    direction: str = "ANY",
    eps: float = 1e-9,
) -> bool:
    # Directional crossing is the basis for inflow/outflow counting.
    direction = direction.upper()
    s1 = line_side(line, prev_point)
    s2 = line_side(line, curr_point)

    if abs(s1) < eps or abs(s2) < eps:
        return False
    if s1 * s2 >= 0:
        return False

    if direction == "ANY":
        return True
    if direction == "NEG_TO_POS":
        return s1 < 0 and s2 > 0
    if direction == "POS_TO_NEG":
        return s1 > 0 and s2 < 0

    raise ValueError("direction must be ANY, NEG_TO_POS, or POS_TO_NEG")


def _point_on_segment(
    point: tuple[float, float],
    start: tuple[float, float],
    end: tuple[float, float],
    *,
    eps: float = 1e-9,
) -> bool:
    (px, py), (ax, ay), (bx, by) = point, start, end
    cross = (bx - ax) * (py - ay) - (by - ay) * (px - ax)
    if abs(cross) > eps:
        return False
    dot = (px - ax) * (bx - ax) + (py - ay) * (by - ay)
    if dot < -eps:
        return False
    sq_len = (bx - ax) * (bx - ax) + (by - ay) * (by - ay)
    if dot - sq_len > eps:
        return False
    return True


def point_in_polygon(point: tuple[float, float], polygon: Sequence[tuple[float, float]]) -> bool:
    # ROI inclusion test used to determine queue occupancy.
    if len(polygon) < 3:
        return False

    x, y = point
    for index in range(len(polygon)):
        start = polygon[index]
        end = polygon[(index + 1) % len(polygon)]
        if _point_on_segment(point, start, end):
            return True

    inside = False
    last = len(polygon) - 1
    for index in range(len(polygon)):
        xi, yi = polygon[index]
        xj, yj = polygon[last]
        intersects = (yi > y) != (yj > y) and x < (xj - xi) * (y - yi) / (yj - yi + 0.0) + xi
        if intersects:
            inside = not inside
        last = index
    return inside


def euclidean_distance(a: tuple[float, float], b: tuple[float, float]) -> float:
    return math.hypot(a[0] - b[0], a[1] - b[1])


@dataclass
class FrameMetrics:
    timestamp_s: float
    occupancy: int
    inflow: int
    outflow: int
    avg_speed: float
    stagnation_ratio: float
    track_ids_in_roi: frozenset[int] = field(default_factory=frozenset)


class WindowAggregator:
    def __init__(self, window_seconds: int) -> None:
        if window_seconds <= 0:
            raise ValueError("window_seconds must be > 0")
        self.window_seconds = int(window_seconds)
        self._current_window_index: int | None = None
        self._buffer: list[FrameMetrics] = []

    def add(self, metrics: FrameMetrics) -> list[dict]:
        # Aggregate frame metrics into fixed windows for forecast-ready CSV rows.
        if metrics.timestamp_s < 0:
            raise ValueError("timestamp_s must be >= 0")

        window_index = int(metrics.timestamp_s // self.window_seconds)
        result: list[dict] = []

        if self._current_window_index is None:
            self._current_window_index = window_index
            self._buffer.append(metrics)
            return result

        if window_index == self._current_window_index:
            self._buffer.append(metrics)
            return result

        if window_index > self._current_window_index:
            if self._buffer:
                result.append(self._aggregate_window(self._current_window_index, self._buffer))
            self._buffer = [metrics]
            self._current_window_index = window_index
            return result

        raise ValueError("FrameMetrics must be added in non-decreasing timestamp order")

    def flush(self) -> list[dict]:
        if self._current_window_index is None or not self._buffer:
            return []
        row = self._aggregate_window(self._current_window_index, self._buffer)
        self._buffer = []
        self._current_window_index = None
        return [row]

    def _aggregate_window(self, window_index: int, frames: list[FrameMetrics]) -> dict:
        start = float(window_index * self.window_seconds)
        end = float((window_index + 1) * self.window_seconds)

        frame_count = len(frames)
        occupancy_mean = sum(frame.occupancy for frame in frames) / frame_count
        avg_speed_mean = sum(frame.avg_speed for frame in frames) / frame_count
        stagnation_mean = sum(frame.stagnation_ratio for frame in frames) / frame_count
        inflow_sum = sum(frame.inflow for frame in frames)
        outflow_sum = sum(frame.outflow for frame in frames)

        unique_ids: set[int] = set()
        for frame in frames:
            unique_ids.update(frame.track_ids_in_roi)

        return {
            "timestamp_start": start,
            "timestamp_end": end,
            "occupancy": occupancy_mean,
            "inflow": int(inflow_sum),
            "outflow": int(outflow_sum),
            "avg_speed": avg_speed_mean,
            "stagnation_ratio": stagnation_mean,
            "unique_persons": len(unique_ids),
        }
