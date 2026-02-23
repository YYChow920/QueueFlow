from __future__ import annotations

from dataclasses import dataclass


@dataclass
class FrameMetrics:
    timestamp_s: float
    occupancy: int
    inflow: int
    outflow: int
    avg_speed: float
    stagnation_ratio: float


class WindowAggregator:
    def __init__(self, window_seconds: int) -> None:
        if window_seconds <= 0:
            raise ValueError("window_seconds must be > 0")
        self.window_seconds = int(window_seconds)
        self._current_window_index: int | None = None
        self._buffer: list[FrameMetrics] = []

    def add(self, m: FrameMetrics) -> list[dict]:
        if m.timestamp_s < 0:
            raise ValueError("timestamp_s must be >= 0")

        window_index = int(m.timestamp_s // self.window_seconds)
        out: list[dict] = []

        if self._current_window_index is None:
            self._current_window_index = window_index
            self._buffer.append(m)
            return out

        if window_index == self._current_window_index:
            self._buffer.append(m)
            return out

        if window_index > self._current_window_index:
            # flush existing window
            if self._buffer:
                out.append(self._aggregate_window(self._current_window_index, self._buffer))
            self._buffer = [m]
            self._current_window_index = window_index
            return out

        # Out-of-order timestamp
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

        n = len(frames)
        occupancy_mean = sum(f.occupancy for f in frames) / n
        avg_speed_mean = sum(f.avg_speed for f in frames) / n
        stagnation_mean = sum(f.stagnation_ratio for f in frames) / n
        inflow_sum = sum(f.inflow for f in frames)
        outflow_sum = sum(f.outflow for f in frames)

        return {
            "timestamp_start": start,
            "timestamp_end": end,
            "occupancy": occupancy_mean,
            "inflow": int(inflow_sum),
            "outflow": int(outflow_sum),
            "avg_speed": avg_speed_mean,
            "stagnation_ratio": stagnation_mean,
        }
