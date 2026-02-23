from __future__ import annotations

import math
from dataclasses import dataclass


@dataclass(frozen=True)
class TrackBox:
    frame: int
    track_id: int
    x: float
    y: float
    w: float
    h: float


def _centroid_x(b: TrackBox) -> float:
    return b.x + 0.5 * b.w


def _centroid_y(b: TrackBox) -> float:
    return b.y + 0.5 * b.h


def _inside_full_frame(cx: float, cy: float, *, W: int, H: int) -> bool:
    return 0.0 <= cx <= float(W) and 0.0 <= cy <= float(H)


def _side(cx: float, *, mid_x: float) -> int:
    # By definition, points on the line belong to the positive side.
    return 1 if cx >= mid_x else -1


def compute_queueflow_like_metrics(
    *,
    boxes_by_frame: dict[int, list[TrackBox]],
    fps: float,
    seq_length: int,
    frame_width: int,
    frame_height: int,
    direction: str = "NEG_TO_POS",
) -> list[dict[str, float]]:
    """Compute per-frame occupancy/inflow/outflow using a full-frame ROI and vertical midline.

    Geometry defaults:
    - ROI: full frame [0,W]x[0,H]
    - Line: x = W/2
    - Direction NEG_TO_POS: left->right counts as inflow, right->left counts as outflow

    Crossing is computed per-ID between consecutive frames only.
    If an ID is missing for a frame, we do not infer crossings across the gap.
    """
    if fps <= 0:
        raise ValueError("fps must be > 0")
    if seq_length <= 0:
        raise ValueError("seq_length must be > 0")

    mid_x = float(frame_width) / 2.0

    last_side: dict[int, int] = {}
    last_frame: dict[int, int] = {}

    out: list[dict[str, float]] = []

    for f in range(1, int(seq_length) + 1):
        boxes = boxes_by_frame.get(f, [])

        occupancy = 0
        inflow = 0
        outflow = 0

        # Compute per-ID occupancy based on centroid inside full frame.
        # (MOT boxes can extend outside; we use centroid rule.)
        for b in boxes:
            cx = _centroid_x(b)
            cy = _centroid_y(b)
            if _inside_full_frame(cx, cy, W=frame_width, H=frame_height):
                occupancy += 1

        # Compute per-ID crossings.
        for b in boxes:
            cx = _centroid_x(b)
            if not math.isfinite(cx):
                continue

            sid = _side(cx, mid_x=mid_x)
            tid = int(b.track_id)

            prev_f = last_frame.get(tid)
            prev_sid = last_side.get(tid)

            if prev_f is not None and prev_sid is not None and prev_f == f - 1:
                if prev_sid != sid:
                    if direction == "NEG_TO_POS":
                        if prev_sid == -1 and sid == 1:
                            inflow += 1
                        elif prev_sid == 1 and sid == -1:
                            outflow += 1
                    else:
                        raise ValueError(f"unsupported direction: {direction}")

            last_frame[tid] = f
            last_side[tid] = sid

        t_start = float((f - 1) / fps)
        t_end = float(f / fps)
        out.append(
            {
                "timestamp_start": t_start,
                "timestamp_end": t_end,
                "occupancy": float(occupancy),
                "inflow": float(inflow),
                "outflow": float(outflow),
                "avg_speed": 0.0,
                "stagnation_ratio": 0.0,
            }
        )

    return out
