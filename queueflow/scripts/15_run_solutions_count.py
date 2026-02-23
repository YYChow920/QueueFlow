from __future__ import annotations

import argparse
import csv
import os
import sys
import time
from pathlib import Path

# Allow running from repo root; ensure our src/ wins over site-packages (for shims like src/lap.py)
sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

import cv2
import numpy as np
import yaml

from solutions_backend.ultra_solutions import (
    deltas_from_cumulative,
    line_points_from_config_line,
    occupancy_from_boxes_centroids_in_polygon,
    region_dict_from_roi_polygon,
)
from timeseries.aggregator import FrameMetrics, WindowAggregator
from utils.config import load_config
from utils.logging import error, info, setup_logging


def _resize_keep_aspect(frame_bgr, resize_width: int | None):
    if resize_width is None:
        return frame_bgr
    h, w = frame_bgr.shape[:2]
    if w == resize_width:
        return frame_bgr
    scale = resize_width / float(w)
    new_h = max(1, int(round(h * scale)))
    return cv2.resize(frame_bgr, (resize_width, new_h), interpolation=cv2.INTER_LINEAR)


def _read_optional_solutions_settings(config_path: Path) -> dict:
    try:
        raw = yaml.safe_load(config_path.read_text(encoding="utf-8"))
    except Exception:
        return {}
    return raw if isinstance(raw, dict) else {}


def _make_writer(out_path: Path, fps: float, frame_shape_hw) -> cv2.VideoWriter:
    h, w = frame_shape_hw
    fourcc = cv2.VideoWriter_fourcc(*"mp4v")
    out_path.parent.mkdir(parents=True, exist_ok=True)
    return cv2.VideoWriter(str(out_path), fourcc, float(fps), (int(w), int(h)))


def _get_region_count(counter, region_name: str) -> int:
    # Primary: official region_counts fields (may be empty in some versions)
    for attr in ("region_counts", "counts", "region_count"):
        if hasattr(counter, attr):
            v = getattr(counter, attr)
            if isinstance(v, dict) and region_name in v:
                return int(v[region_name])

    # Fallback: count detections whose centroids fall inside ROI polygon.
    region = getattr(counter, "region", None)
    tracks = getattr(counter, "tracks", None)
    if isinstance(region, dict) and region_name in region and tracks is not None:
        boxes = getattr(tracks, "boxes", None)
        xyxy = getattr(boxes, "xyxy", None) if boxes is not None else None
        if xyxy is not None:
            return occupancy_from_boxes_centroids_in_polygon(xyxy, region[region_name])

    raise RuntimeError("Failed to read occupancy from RegionCounter")


def _get_in_out(counter, processed_result=None) -> tuple[int, int]:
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
    raise RuntimeError("Failed to read in/out from ObjectCounter")


def _process_solution(counter, frame_bgr):
    if hasattr(counter, "process"):
        return counter.process(frame_bgr)
    if callable(counter):
        return counter(frame_bgr)
    raise RuntimeError("Solution counter is neither callable nor has .process()")


def _get_annotated(counter, processed_result, fallback_frame_bgr):
    if isinstance(processed_result, dict):
        for k in ("im0", "annotated_frame", "frame", "plot_im"):
            if k in processed_result and processed_result[k] is not None:
                return processed_result[k]

    # Ultralytics Solutions returns SolutionResults objects with .plot_im.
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
    return fallback_frame_bgr


def main() -> int:
    parser = argparse.ArgumentParser(description="Ultralytics Solutions counting runner (RegionCounter + ObjectCounter)")
    parser.add_argument("--config", required=True)
    parser.add_argument("--tracker", default=None, help="Ultralytics tracker config (default from YAML or botsort.yaml)")
    parser.add_argument("--conf", type=float, default=None, help="Detector confidence threshold (default from YAML or 0.25)")
    parser.add_argument("--iou", type=float, default=None, help="Detector IoU threshold (default from YAML or 0.7)")
    parser.add_argument("--device", default=None, help="Device string, e.g. cpu, 0, mps (default from YAML or None)")
    parser.add_argument("--max-seconds", type=float, default=None, help="Optional cap for a quick smoke run")
    args = parser.parse_args()

    setup_logging()

    try:
        # Prevent ultralytics from trying to auto-install missing deps via a bare `pip`.
        # We'll handle missing optional deps (e.g., lap) with a clear message and graceful degradation.
        os.environ.setdefault("YOLO_AUTOINSTALL", "false")

        cfg = load_config(args.config)
        cfg.output_dir.mkdir(parents=True, exist_ok=True)

        config_path = Path(args.config)
        opt = _read_optional_solutions_settings(config_path)

        from ultralytics import solutions

        model_path = cfg.detector_weights_path
        classes = opt.get("solutions_classes", [0])
        if not isinstance(classes, list) or not classes:
            classes = [0]

        tracker = args.tracker or opt.get("solutions_tracker") or "botsort.yaml"
        conf = float(args.conf if args.conf is not None else opt.get("solutions_conf", 0.25))
        iou = float(args.iou if args.iou is not None else opt.get("solutions_iou", 0.7))
        device = args.device if args.device is not None else opt.get("solutions_device")

        video_path = cfg.input_video_path
        video_id = video_path.stem

        # Build regions
        region = region_dict_from_roi_polygon(cfg.roi_polygon, name="roi")
        region_name = "roi"
        entry_line = line_points_from_config_line(cfg.entry_line)
        exit_line = line_points_from_config_line(cfg.exit_line)

        # Initialize counters
        region_counter = solutions.RegionCounter(
            model=model_path,
            region=region,
            tracker=tracker,
            classes=classes,
            conf=conf,
            iou=iou,
            device=device,
        )

        entry_counter = None
        exit_counter = None
        try:
            entry_counter = solutions.ObjectCounter(
                model=model_path,
                region=entry_line,
                tracker=tracker,
                classes=classes,
                conf=conf,
                iou=iou,
                device=device,
            )
            exit_counter = solutions.ObjectCounter(
                model=model_path,
                region=exit_line,
                tracker=tracker,
                classes=classes,
                conf=conf,
                iou=iou,
                device=device,
            )
        except ModuleNotFoundError as e:
            # Common on macOS/Python 3.14 without Xcode CLT: lap cannot be compiled.
            if getattr(e, "name", None) == "lap" or "lap" in str(e):
                info(
                    "solutions_object_counter_skipped_missing_lap",
                    note="Skipping ObjectCounter (entry/exit lines) because dependency 'lap' is missing. Install Xcode Command Line Tools or use Python 3.10/3.11 with a prebuilt wheel to enable tracking-based counters.",
                )
            else:
                raise

        cap = cv2.VideoCapture(str(video_path))
        if not cap.isOpened():
            raise FileNotFoundError(f"Failed to open video: {video_path}")

        fps = float(cap.get(cv2.CAP_PROP_FPS) or 0.0) or 30.0

        out_metrics = cfg.output_dir / f"metrics_solutions_{video_id}.csv"
        out_preview = cfg.output_dir / f"preview_solutions_{video_id}.mp4"

        aggregator = WindowAggregator(window_seconds=cfg.window_seconds)

        frame_index = 0
        processed_frames = 0
        written_rows = 0

        entry_in_cum: list[int] = []
        exit_out_cum: list[int] = []
        occupancy_series: list[int] = []
        timestamps: list[float] = []

        writer = None

        start_t = time.perf_counter()

        with out_metrics.open("w", newline="", encoding="utf-8") as f:
            csv_writer = csv.DictWriter(
                f,
                fieldnames=[
                    "timestamp_start",
                    "timestamp_end",
                    "occupancy",
                    "inflow",
                    "outflow",
                    "avg_speed",
                    "stagnation_ratio",
                ],
            )
            csv_writer.writeheader()

            while True:
                ok, frame = cap.read()
                if not ok:
                    break

                ts = frame_index / fps
                if args.max_seconds is not None and ts > float(args.max_seconds):
                    break

                frame = _resize_keep_aspect(frame, cfg.resize_width)

                # Chain solutions so preview includes ROI + entry + exit overlays.
                r1 = _process_solution(region_counter, frame)
                ann = _get_annotated(region_counter, r1, frame)

                r2 = None
                if entry_counter is not None:
                    r2 = _process_solution(entry_counter, ann)
                    ann = _get_annotated(entry_counter, r2, ann)

                r3 = None
                if exit_counter is not None:
                    r3 = _process_solution(exit_counter, ann)
                    ann = _get_annotated(exit_counter, r3, ann)

                if writer is None:
                    h, w = ann.shape[:2]
                    writer = _make_writer(out_preview, fps=min(30.0, fps), frame_shape_hw=(h, w))

                occ = _get_region_count(region_counter, region_name)
                if entry_counter is not None:
                    entry_in, _entry_out = _get_in_out(entry_counter, r2)
                else:
                    entry_in = 0

                if exit_counter is not None:
                    _exit_in, exit_out = _get_in_out(exit_counter, r3)
                else:
                    exit_out = 0

                occupancy_series.append(int(occ))
                entry_in_cum.append(int(entry_in))
                exit_out_cum.append(int(exit_out))
                timestamps.append(float(ts))

                # We'll compute deltas after the loop; write preview frame now.
                writer.write(ann)

                processed_frames += 1
                frame_index += 1

            cap.release()
            if writer is not None:
                writer.release()

            entry_in_delta = deltas_from_cumulative(entry_in_cum)
            exit_out_delta = deltas_from_cumulative(exit_out_cum)

            # Derivation choice (documented):
            # - inflow := entry_line in_delta
            # - outflow := exit_line out_delta
            for ts, occ, inflow, outflow in zip(timestamps, occupancy_series, entry_in_delta, exit_out_delta, strict=False):
                fm = FrameMetrics(
                    timestamp_s=float(ts),
                    occupancy=int(occ),
                    inflow=int(inflow),
                    outflow=int(outflow),
                    avg_speed=0.0,
                    stagnation_ratio=0.0,
                )
                rows = aggregator.add(fm)
                for row in rows:
                    csv_writer.writerow(row)
                    written_rows += 1

            for row in aggregator.flush():
                csv_writer.writerow(row)
                written_rows += 1

        elapsed = time.perf_counter() - start_t
        eff_fps = (processed_frames / elapsed) if elapsed > 0 else 0.0

        info(
            "solutions_count_done",
            video=str(video_path),
            metrics_csv=str(out_metrics),
            preview_mp4=str(out_preview),
            processed_frames=processed_frames,
            elapsed_s=round(elapsed, 3),
            effective_fps=round(eff_fps, 3),
            windows_written=written_rows,
            ultralytics_solutions="RegionCounter+ObjectCounter",
            tracker=tracker,
            classes=classes,
            conf=conf,
            iou=iou,
            device=device,
            inflow_definition="entry_in_delta",
            outflow_definition="exit_out_delta",
        )

        print(f"[QueueFlow] Solutions metrics CSV written to: {out_metrics}")
        print(f"[QueueFlow] Solutions preview video written to: {out_preview}")
        print("[QueueFlow] Note: avg_speed/stagnation_ratio are set to 0.0 in solutions metrics")
        print("[QueueFlow] Note: swapping line point order flips in/out counts (when ObjectCounter is enabled)")
        print("[QueueFlow] Note: if 'lap' is missing, ObjectCounter is skipped (in/out become 0)")

        return 0

    except Exception as e:  # noqa: BLE001
        error("solutions_count_failed", error=str(e))
        print(f"[QueueFlow] ERROR: {e}", file=sys.stderr)
        return 2


if __name__ == "__main__":
    raise SystemExit(main())
