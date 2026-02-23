from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Any, Iterable

import cv2
import numpy as np


@dataclass(frozen=True)
class RegionCounterFrame:
    timestamp_s: float
    occupancy: int
    annotated_bgr: Any  # numpy ndarray


@dataclass(frozen=True)
class ObjectCounterFrame:
    timestamp_s: float
    in_count: int
    out_count: int
    in_delta: int
    out_delta: int
    annotated_bgr: Any  # numpy ndarray


def deltas_from_cumulative(cumulative: Iterable[int]) -> list[int]:
    """Compute per-frame non-negative deltas from a cumulative count series.

    Examples:
        [0, 0, 1, 1, 3] -> [0, 0, 1, 0, 2]

    Notes:
    - The first delta is the first value (assuming counters start at 0).
    - Any negative jumps are clamped to 0 (defensive; counters should be monotonic).
    """

    values = [int(x) for x in cumulative]
    if not values:
        return []

    out: list[int] = [max(0, values[0])]
    for prev, cur in zip(values, values[1:], strict=False):
        out.append(max(0, int(cur) - int(prev)))
    return out


def region_dict_from_roi_polygon(roi_polygon: Iterable[tuple[float, float]], *, name: str = "roi") -> dict[str, list[tuple[int, int]]]:
    pts = [(int(round(x)), int(round(y))) for x, y in roi_polygon]
    if len(pts) < 3:
        raise ValueError("roi_polygon must have >= 3 points")
    return {name: pts}


def line_points_from_config_line(line: tuple[tuple[float, float], tuple[float, float]]) -> list[tuple[int, int]]:
    (x1, y1), (x2, y2) = line
    return [(int(round(x1)), int(round(y1))), (int(round(x2)), int(round(y2)))]


def _resize_keep_aspect(frame_bgr, resize_width: int | None):
    if resize_width is None:
        return frame_bgr
    h, w = frame_bgr.shape[:2]
    if w == resize_width:
        return frame_bgr
    scale = resize_width / float(w)
    new_h = max(1, int(round(h * scale)))
    return cv2.resize(frame_bgr, (resize_width, new_h), interpolation=cv2.INTER_LINEAR)


def occupancy_from_boxes_centroids_in_polygon(boxes_xyxy: Any, roi_polygon: Iterable[tuple[int, int]]) -> int:
    """Compute ROI occupancy by counting bbox centroids inside a polygon.

    Args:
        boxes_xyxy: array-like of shape (N, 4) as [x1, y1, x2, y2]. Can be numpy, torch, etc.
        roi_polygon: iterable of (x, y) integer points (>=3) forming a polygon.

    Returns:
        Number of centroids inside/on the polygon boundary.
    """

    roi = np.asarray(list(roi_polygon), dtype=np.int32)
    if roi.ndim != 2 or roi.shape[0] < 3 or roi.shape[1] != 2:
        raise ValueError("roi_polygon must be an iterable of (x, y) points with length >= 3")

    xyxy = boxes_xyxy
    if xyxy is None:
        return 0
    xyxy = xyxy.cpu().numpy() if hasattr(xyxy, "cpu") else np.asarray(xyxy)
    if xyxy.size == 0:
        return 0
    if xyxy.ndim != 2 or xyxy.shape[1] != 4:
        raise ValueError("boxes_xyxy must have shape (N, 4)")

    cx = (xyxy[:, 0] + xyxy[:, 2]) * 0.5
    cy = (xyxy[:, 1] + xyxy[:, 3]) * 0.5
    inside = 0
    for x, y in zip(cx.tolist(), cy.tolist(), strict=False):
        inside += 1 if cv2.pointPolygonTest(roi, (float(x), float(y)), False) >= 0 else 0
    return int(inside)


def _get_count_from_region_counter(counter: Any, region_name: str) -> int:
    # Ultralytics Solutions has changed attribute names across versions.
    for attr in ("region_counts", "counts", "region_count"):
        if hasattr(counter, attr):
            val = getattr(counter, attr)
            if isinstance(val, dict) and region_name in val:
                return int(val[region_name])
    # Some versions store the last results in a dict-like object.
    for attr in ("results", "result"):
        if hasattr(counter, attr):
            r = getattr(counter, attr)
            if isinstance(r, dict):
                for key in ("region_counts", "counts"):
                    if key in r and isinstance(r[key], dict) and region_name in r[key]:
                        return int(r[key][region_name])
    # Fallback: some ultralytics versions keep detections in counter.tracks but don't populate region_counts.
    # In that case, occupancy should be derived by counting detections whose centroids fall inside the ROI polygon.
    if hasattr(counter, "tracks") and hasattr(counter, "region") and isinstance(getattr(counter, "region"), dict):
        region = getattr(counter, "region")
        if region_name in region:
            tracks = getattr(counter, "tracks")
            boxes = getattr(tracks, "boxes", None)
            xyxy = getattr(boxes, "xyxy", None) if boxes is not None else None
            if xyxy is not None:
                return occupancy_from_boxes_centroids_in_polygon(xyxy, region[region_name])

    raise RuntimeError("Failed to read occupancy from RegionCounter (unsupported ultralytics.solutions API)")


def _get_in_out_from_object_counter(counter: Any, processed_result: Any | None = None) -> tuple[int, int]:
    if processed_result is not None:
        for in_attr, out_attr in (
            ("in_count", "out_count"),
            ("in_counts", "out_counts"),
            ("inCount", "outCount"),
        ):
            if hasattr(processed_result, in_attr) and hasattr(processed_result, out_attr):
                return (int(getattr(processed_result, in_attr)), int(getattr(processed_result, out_attr)))

    for in_attr, out_attr in (
        ("in_count", "out_count"),
        ("in_counts", "out_counts"),
        ("inCount", "outCount"),
    ):
        if hasattr(counter, in_attr) and hasattr(counter, out_attr):
            return (int(getattr(counter, in_attr)), int(getattr(counter, out_attr)))

    for attr in ("results", "result"):
        if hasattr(counter, attr):
            r = getattr(counter, attr)
            if isinstance(r, dict) and "in_count" in r and "out_count" in r:
                return (int(r["in_count"]), int(r["out_count"]))

    raise RuntimeError("Failed to read in/out counts from ObjectCounter (unsupported ultralytics.solutions API)")


def _process_solution(counter: Any, frame_bgr):
    # Support both callable and .process() style.
    if hasattr(counter, "process"):
        return counter.process(frame_bgr)
    if callable(counter):
        return counter(frame_bgr)
    raise RuntimeError("Solution counter is neither callable nor has .process()")


def _get_annotated_frame(counter: Any, processed_result: Any, fallback_frame_bgr):
    # Try common outputs in order.
    if isinstance(processed_result, dict):
        for k in ("im0", "annotated_frame", "frame", "plot_im"):
            if k in processed_result and processed_result[k] is not None:
                return processed_result[k]

    # Ultralytics Solutions typically returns a SolutionResults object with .plot_im
    for attr in ("plot_im", "im0", "annotated_frame", "frame"):
        if hasattr(processed_result, attr):
            v = getattr(processed_result, attr)
            if v is not None:
                return v

    for attr in ("im0", "annotated_frame", "frame"):
        if hasattr(counter, attr):
            v = getattr(counter, attr)
            if v is not None:
                return v

    # Last resort: use input frame
    return fallback_frame_bgr


def run_region_counter(
    *,
    video_path: str | Path,
    region_polygon_dict: dict[str, list[tuple[int, int]]],
    model_path: str,
    tracker: str = "botsort.yaml",
    classes: list[int] | None = None,
    conf: float = 0.25,
    iou: float = 0.7,
    device: str | None = None,
    resize_width: int | None = None,
    max_seconds: float | None = None,
) -> list[RegionCounterFrame]:
    """Run Ultralytics Solutions RegionCounter.

    Returns a list of per-frame occupancy + annotated frames.

    Note: This function reads the full video (or up to max_seconds) and holds annotated frames in memory.
    The CLI runner typically streams frames to a video writer instead.
    """

    from ultralytics import solutions  # lazy import

    classes = [0] if classes is None else classes

    region_name = next(iter(region_polygon_dict.keys()))
    counter = solutions.RegionCounter(
        model=model_path,
        region=region_polygon_dict,
        tracker=tracker,
        classes=classes,
        conf=conf,
        iou=iou,
        device=device,
    )

    cap = cv2.VideoCapture(str(Path(video_path)))
    if not cap.isOpened():
        raise FileNotFoundError(f"Failed to open video: {video_path}")

    fps = float(cap.get(cv2.CAP_PROP_FPS) or 0.0) or 30.0
    frames: list[RegionCounterFrame] = []
    frame_index = 0

    try:
        while True:
            ok, frame = cap.read()
            if not ok:
                break

            ts = frame_index / fps
            if max_seconds is not None and ts > max_seconds:
                break

            frame = _resize_keep_aspect(frame, resize_width)

            res = _process_solution(counter, frame)
            annotated = _get_annotated_frame(counter, res, frame)
            occupancy = _get_count_from_region_counter(counter, region_name)

            frames.append(RegionCounterFrame(timestamp_s=ts, occupancy=occupancy, annotated_bgr=annotated))
            frame_index += 1

    finally:
        cap.release()

    return frames


def run_object_counter(
    *,
    video_path: str | Path,
    line_points: list[tuple[int, int]],
    model_path: str,
    tracker: str = "botsort.yaml",
    classes: list[int] | None = None,
    conf: float = 0.25,
    iou: float = 0.7,
    device: str | None = None,
    resize_width: int | None = None,
    max_seconds: float | None = None,
) -> list[ObjectCounterFrame]:
    """Run Ultralytics Solutions ObjectCounter on a line region.

    Returns per-frame in/out cumulative counts and deltas.

    Important: point order affects in/out direction; swapping points flips the sign.
    """

    from ultralytics import solutions  # lazy import

    classes = [0] if classes is None else classes

    counter = solutions.ObjectCounter(
        model=model_path,
        region=line_points,
        tracker=tracker,
        classes=classes,
        conf=conf,
        iou=iou,
        device=device,
    )

    cap = cv2.VideoCapture(str(Path(video_path)))
    if not cap.isOpened():
        raise FileNotFoundError(f"Failed to open video: {video_path}")

    fps = float(cap.get(cv2.CAP_PROP_FPS) or 0.0) or 30.0
    frame_index = 0

    in_cum: list[int] = []
    out_cum: list[int] = []
    annotated_frames: list[Any] = []
    timestamps: list[float] = []

    try:
        while True:
            ok, frame = cap.read()
            if not ok:
                break

            ts = frame_index / fps
            if max_seconds is not None and ts > max_seconds:
                break

            frame = _resize_keep_aspect(frame, resize_width)

            res = _process_solution(counter, frame)
            annotated = _get_annotated_frame(counter, res, frame)
            in_count, out_count = _get_in_out_from_object_counter(counter, res)

            timestamps.append(ts)
            in_cum.append(in_count)
            out_cum.append(out_count)
            annotated_frames.append(annotated)

            frame_index += 1

    finally:
        cap.release()

    in_delta = deltas_from_cumulative(in_cum)
    out_delta = deltas_from_cumulative(out_cum)

    out: list[ObjectCounterFrame] = []
    for ts, ic, oc, idel, odel, ann in zip(
        timestamps, in_cum, out_cum, in_delta, out_delta, annotated_frames, strict=False
    ):
        out.append(
            ObjectCounterFrame(
                timestamp_s=float(ts),
                in_count=int(ic),
                out_count=int(oc),
                in_delta=int(idel),
                out_delta=int(odel),
                annotated_bgr=ann,
            )
        )

    return out
