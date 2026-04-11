from __future__ import annotations

"""QueueFlow backend orchestration and pipeline commands.

Report linkage:
- Chapter 3.5 / 4.4: staged backend workflow (sanity, qc, preview, pipeline)
- Chapter 4.5: queue metrics generation from tracked observations
- Chapter 4.6: forecast and recommendation generation

Reference linkage used in report:
- [1] Python standard library docs
- [8]-[10] Ultralytics YOLO docs (detection/prediction integration)
- [11] OpenCV docs (video reading/drawing)
- [12] Supervision ByteTrack docs
"""

import argparse
import csv
import importlib.util
import json
import sys
import time
from collections.abc import Callable
from dataclasses import asdict
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import cv2
import numpy as np

MODULE_ROOT = Path(__file__).resolve().parent


def _load_module(module_name: str, module_path: Path, *, aliases: tuple[str, ...] = ()):
    # Dynamically load numbered modules so simplified file names (1.core.py,
    # 3.preview/*, 4.forecast/*) can still be imported in a controlled runtime.
    spec = importlib.util.spec_from_file_location(module_name, module_path)
    if spec is None or spec.loader is None:
        raise ImportError(f"Could not load module {module_name} from {module_path}")
    module = importlib.util.module_from_spec(spec)
    sys.modules[module_name] = module
    spec.loader.exec_module(module)
    for alias in aliases:
        sys.modules.setdefault(alias, module)
    return module

CORE_MODULE_PATH = MODULE_ROOT / "1.core.py"
CORE_MODULE = _load_module("queueflow_numbered_core_runtime", CORE_MODULE_PATH)
sys.modules.setdefault("core", CORE_MODULE)

LATENCY_PROFILE_VERSION = CORE_MODULE.LATENCY_PROFILE_VERSION
ConfigError = CORE_MODULE.ConfigError
LatencyBreakdown = CORE_MODULE.LatencyBreakdown
QueueFlowConfig = CORE_MODULE.QueueFlowConfig
_infer_project_root = CORE_MODULE._infer_project_root
build_latency_profile_payload = CORE_MODULE.build_latency_profile_payload
error = CORE_MODULE.error
format_latency_one_liner = CORE_MODULE.format_latency_one_liner
info = CORE_MODULE.info
load_config = CORE_MODULE.load_config
log_event = CORE_MODULE.log_event
queue_state_badge = CORE_MODULE.queue_state_badge
setup_logging = CORE_MODULE.setup_logging
try_read_latency_profile = CORE_MODULE.try_read_latency_profile
warn = CORE_MODULE.warn

FORECAST_MODULE = _load_module("queueflow_numbered_forecast_queue_projection", MODULE_ROOT / "4.forecast" / "queue_projection.py", aliases=("queue_projection",))
RATE_ESTIMATOR_MODULE = _load_module("queueflow_numbered_forecast_rate_estimator", MODULE_ROOT / "4.forecast" / "rate_estimator.py", aliases=("rate_estimator",))
METRICS_BINNING_MODULE = _load_module("queueflow_numbered_forecast_metrics_binning", MODULE_ROOT / "4.forecast" / "metrics_binning.py", aliases=("metrics_binning",))
PREVIEW_TRACKING_MODULE = _load_module("queueflow_numbered_preview_tracking", MODULE_ROOT / "3.preview" / "tracking.py", aliases=("tracking",))
PREVIEW_CORE_MODULE = _load_module("queueflow_numbered_preview_core", MODULE_ROOT / "3.preview" / "preview_core.py", aliases=("preview_core",))
RECOMMEND_RULES_MODULE = _load_module("queueflow_numbered_recommend_rules", MODULE_ROOT / "5.recommend" / "rules.py", aliases=("rules",))

project_queue = FORECAST_MODULE.project_queue
estimate_rates_from_windows = RATE_ESTIMATOR_MODULE.estimate_rates_from_windows
bin_metrics_rows = METRICS_BINNING_MODULE.bin_metrics_rows
VideoReader = PREVIEW_CORE_MODULE.VideoReader
YOLOv8PersonDetector = PREVIEW_TRACKING_MODULE.YOLOv8PersonDetector
Line = PREVIEW_CORE_MODULE.Line
crossed_line = PREVIEW_CORE_MODULE.crossed_line
euclidean_distance = PREVIEW_CORE_MODULE.euclidean_distance
point_in_polygon = PREVIEW_CORE_MODULE.point_in_polygon
ByteTrackTracker = PREVIEW_TRACKING_MODULE.ByteTrackTracker
FrameMetrics = PREVIEW_CORE_MODULE.FrameMetrics
WindowAggregator = PREVIEW_CORE_MODULE.WindowAggregator
generate_recommendations = RECOMMEND_RULES_MODULE.generate_recommendations


def _rows(path: Path) -> list[dict[str, str]]:
    # Shared CSV reader for pipeline artefacts.
    with path.open("r", encoding="utf-8", newline="") as handle:
        return list(csv.DictReader(handle))


def _write_csv(path: Path, fields: list[str], rows: list[dict[str, object]]) -> None:
    # Keep deterministic field order in artefacts so reports/tests are stable.
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=fields)
        writer.writeheader()
        writer.writerows([{key: row.get(key, "") for key in fields} for row in rows])


def _write_json(path: Path, payload: dict[str, Any]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(payload, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")


def _artifact_path(cfg: QueueFlowConfig, prefix: str, suffix: str) -> Path:
    return cfg.output_dir / f"{prefix}_{cfg.input_video_path.stem}.{suffix}"


def _float_rows(path: Path) -> list[dict[str, float]]:
    return [{key: float(value or 0) for key, value in row.items()} for row in _rows(path)]


def _draw_overlay(image: np.ndarray, cfg: QueueFlowConfig, entry_line: Line, exit_line: Line) -> None:
    # Reviewer-facing visual evidence: ROI polygon + directional entry/exit lines
    # used by queue inflow/outflow interpretation.
    polygon = np.array([[int(x), int(y)] for x, y in cfg.roi_polygon], dtype=np.int32).reshape((-1, 1, 2))
    cv2.polylines(image, [polygon], True, (0, 255, 0), 2)
    for label, line, color in ((f"ENTRY ({cfg.entry_direction})", entry_line, (255, 0, 0)), (f"EXIT ({cfg.exit_direction})", exit_line, (0, 0, 255))):
        start = (int(line.p1[0]), int(line.p1[1]))
        end = (int(line.p2[0]), int(line.p2[1]))
        cv2.line(image, start, end, color, 2)
        cv2.putText(image, label, start, cv2.FONT_HERSHEY_SIMPLEX, 0.6, color, 2, cv2.LINE_AA)


def _process_tracks(frame_time_s: float, tracks: list[Any], cfg: QueueFlowConfig, entry_line: Line, exit_line: Line, previous: dict[int, tuple[tuple[float, float], float]], seen_in: set[int] | None = None, seen_out: set[int] | None = None) -> tuple[int, int, int, float, float, set[int], dict[int, tuple[tuple[float, float], float]]]:
    # Core queue metric extraction:
    # - occupancy from ROI inclusion
    # - inflow/outflow from directional line crossing
    # - movement speed + stagnation from temporal track continuity
    occupancy = inflow = outflow = still_count = 0
    inside_ids: set[int] = set()
    speeds: list[float] = []
    for track in tracks:
        x1, y1, x2, y2 = [float(value) for value in track.xyxy]
        center = (x1 + x2) / 2.0, (y1 + y2) / 2.0
        if point_in_polygon(center, cfg.roi_polygon):
            occupancy += 1
            inside_ids.add(track.track_id)
        if track.track_id in previous:
            previous_center, previous_time = previous[track.track_id]
            delta_t = frame_time_s - previous_time
            if delta_t > 0:
                speed = euclidean_distance(previous_center, center) / delta_t
                speeds.append(speed)
                if speed < cfg.stagnation_speed_threshold_px_s:
                    still_count += 1
            crossed_entry = crossed_line(entry_line, previous_center, center, direction=cfg.entry_direction)
            crossed_exit = crossed_line(exit_line, previous_center, center, direction=cfg.exit_direction)
            if crossed_entry and (seen_in is None or track.track_id not in seen_in):
                inflow += 1
                if seen_in is not None:
                    seen_in.add(track.track_id)
            if crossed_exit and (seen_out is None or track.track_id not in seen_out):
                outflow += 1
                if seen_out is not None:
                    seen_out.add(track.track_id)
        previous[track.track_id] = (center, frame_time_s)
    avg_speed = sum(speeds) / len(speeds) if speeds else 0.0
    stagnation = (still_count / len(speeds)) if speeds else 0.0
    return occupancy, inflow, outflow, avg_speed, stagnation, inside_ids, previous


def sanity_check_main(argv: list[str] | None = None) -> int:
    # Step 1 in review flow: verify config and input path before heavy compute.
    parser = argparse.ArgumentParser(description="QueueFlow input sanity check")
    parser.add_argument("--config", required=True)
    try:
        cfg = load_config(parser.parse_args(argv).config)
    except Exception as exc:  # noqa: BLE001
        print(f"[QueueFlow] SANITY CHECK: FAIL - {exc}")
        return 1

    ok = True
    if cfg.input_video_path.exists():
        print(f"[QueueFlow] SANITY CHECK: OK   - input_video_path exists: {cfg.input_video_path}")
    else:
        ok = False
        print(f"[QueueFlow] SANITY CHECK: FAIL - input_video_path missing: {cfg.input_video_path}")
        print("[QueueFlow] NEXT - Launch python scripts/launch_ui.py and upload a short local video in the UI.")
        print("[QueueFlow] NEXT - If you want a reusable template, start from configs/mobile_cam1.yaml.")
    cfg.output_dir.mkdir(parents=True, exist_ok=True)
    print(f"[QueueFlow] SANITY CHECK: OK   - output_dir ready: {cfg.output_dir}")
    for name, points, minimum in (("roi_polygon", cfg.roi_polygon, 3), ("entry_line", cfg.entry_line, 2), ("exit_line", cfg.exit_line, 2)):
        valid = len(points) >= minimum
        ok = ok and valid
        print(f"[QueueFlow] SANITY CHECK: {'OK   ' if valid else 'FAIL'} - {name} shape {'OK' if valid else 'invalid'}")
    print(f"[QueueFlow] SANITY CHECK: {'PASS' if ok else 'FAIL'}")
    return 0 if ok else 1


def inspect_video_qc_main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="QueueFlow mobile clip QC inspector")
    parser.add_argument("--config", required=True)
    parser.add_argument("--sample-fps", type=float, default=1.0)
    parser.add_argument("--max-seconds", type=int, default=120)
    parser.add_argument("--downscale-width", type=int, default=320)
    args = parser.parse_args(argv)
    cfg = load_config(args.config)
    cap = cv2.VideoCapture(str(cfg.input_video_path))
    if not cap.isOpened():
        print(f"[QueueFlow] QC: FAIL - cannot open video: {cfg.input_video_path}")
        return 1

    fps = float(cap.get(cv2.CAP_PROP_FPS) or 0.0)
    frame_count = int(cap.get(cv2.CAP_PROP_FRAME_COUNT) or 0)
    duration = (frame_count / fps) if fps > 0 and frame_count > 0 else None
    step = max(1, int(round((fps or 30.0) / max(args.sample_fps, 0.1))))
    previous = None
    motion_values: list[float] = []
    for _ in range(args.max_seconds):
        for _ in range(step - 1):
            cap.grab()
        ok, frame = cap.read()
        if not ok or frame is None:
            break
        gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
        if args.downscale_width and gray.shape[1] > args.downscale_width:
            scale = args.downscale_width / gray.shape[1]
            gray = cv2.resize(gray, (args.downscale_width, max(1, int(gray.shape[0] * scale))))
        gray = cv2.GaussianBlur(gray, (5, 5), 0)
        if previous is not None:
            motion_values.append(float(cv2.absdiff(previous, gray).mean()) / 255.0)
        previous = gray
    cap.release()

    payload = {
        "created_at": datetime.now(timezone.utc).isoformat(),
        "video_metadata": {
            "video_id": cfg.input_video_path.stem,
            "input_video_path": str(cfg.input_video_path),
            "fps": fps,
            "frame_count": frame_count,
            "duration_seconds": duration,
        },
        "qc_flags": {
            "very_short": bool(duration and duration < 40),
            "too_short": bool(duration and duration < 120),
            "shaky": bool(motion_values and sum(motion_values) / len(motion_values) > 0.03),
        },
        "motion": {
            "method": "mean_abs_frame_diff",
            "samples_used": len(motion_values),
            "mean_motion": round(sum(motion_values) / len(motion_values), 4) if motion_values else 0.0,
        },
        "recommended_settings": {
            "recommended_window_seconds": 1.0 if duration and duration < 120 else 2.0,
            "recommended_forecast_bin_seconds": 60,
        },
    }
    out_path = cfg.output_dir / "qc" / f"video_qc_{cfg.input_video_path.stem}.json"
    _write_json(out_path, payload)
    print(f"[QueueFlow] QC JSON written to: {out_path}")
    return 0


def preview_overlay_main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Export an annotated preview clip")
    parser.add_argument("--config", required=True)
    parser.add_argument("--max-seconds", type=float, default=10.0)
    parser.add_argument("--force", action="store_true")
    args = parser.parse_args(argv)
    cfg = load_config(args.config)
    if not cfg.save_preview_video and not args.force:
        print("[QueueFlow] Preview overlay disabled by config (save_preview_video=false). Use --force to override.")
        return 2

    detector = YOLOv8PersonDetector(cfg.detector_weights_path, conf_threshold=0.25)
    tracker = ByteTrackTracker(frame_rate=max(1, int(round(cfg.frame_sample_fps))))
    reader = VideoReader(cfg.input_video_path, sample_fps=cfg.frame_sample_fps, resize_width=cfg.resize_width)
    entry_line = Line(*cfg.entry_line)
    exit_line = Line(*cfg.exit_line)
    previous: dict[int, tuple[tuple[float, float], float]] = {}
    output_path = _artifact_path(cfg, "preview", "mp4")
    writer = None

    for frame in reader:
        if frame.timestamp_s > args.max_seconds:
            break
        frame_image = frame.image_bgr.copy()
        tracks = tracker.update(detector.detect(frame_image))
        occupancy, inflow, outflow, avg_speed, stagnation, _, previous = _process_tracks(frame.timestamp_s, tracks, cfg, entry_line, exit_line, previous)
        for track in tracks:
            x1, y1, x2, y2 = [int(value) for value in track.xyxy]
            cv2.rectangle(frame_image, (x1, y1), (x2, y2), (0, 255, 255), 2)
        _draw_overlay(frame_image, cfg, entry_line, exit_line)
        cv2.putText(frame_image, f"occ={occupancy} in={inflow} out={outflow} speed={avg_speed:.1f}px/s stagnation={stagnation:.2f}", (20, 30), cv2.FONT_HERSHEY_SIMPLEX, 0.6, (255, 255, 255), 2, cv2.LINE_AA)
        if writer is None:
            height, width = frame_image.shape[:2]
            cfg.output_dir.mkdir(parents=True, exist_ok=True)
            writer = cv2.VideoWriter(str(output_path), cv2.VideoWriter_fourcc(*"mp4v"), float(cfg.frame_sample_fps), (width, height))
        writer.write(frame_image)

    if writer is not None:
        writer.release()
    print(f"[QueueFlow] Preview video written to: {output_path}")
    return 0


def run_vision_pipeline_main(argv: list[str] | None = None) -> int:
    # Chapter 4.4 implementation entry:
    # frame sampling -> detection -> tracking -> queue metrics aggregation.
    parser = argparse.ArgumentParser(description="QueueFlow vision pipeline")
    parser.add_argument("--config", required=True)
    args = parser.parse_args(argv)
    cfg = load_config(args.config)
    detector = YOLOv8PersonDetector(cfg.detector_weights_path, conf_threshold=0.25)
    tracker = ByteTrackTracker(frame_rate=max(1, int(round(cfg.frame_sample_fps))))
    reader = VideoReader(cfg.input_video_path, sample_fps=cfg.frame_sample_fps, resize_width=cfg.resize_width)
    entry_line = Line(*cfg.entry_line)
    exit_line = Line(*cfg.exit_line)
    aggregator = WindowAggregator(cfg.window_seconds)
    previous: dict[int, tuple[tuple[float, float], float]] = {}
    seen_in: set[int] = set()
    seen_out: set[int] = set()
    rows: list[dict[str, object]] = []
    start = time.perf_counter()
    processed_frames = 0
    detect_total_ms = track_total_ms = post_total_ms = 0.0

    # Per-frame loop computes both queue signals and timing evidence.
    for frame in reader:
        processed_frames += 1
        detect_start = time.perf_counter()
        detections = detector.detect(frame.image_bgr)
        detect_ms = (time.perf_counter() - detect_start) * 1000.0
        track_start = time.perf_counter()
        tracks = tracker.update(detections)
        track_ms = (time.perf_counter() - track_start) * 1000.0
        post_start = time.perf_counter()
        occupancy, inflow, outflow, avg_speed, stagnation, inside_ids, previous = _process_tracks(frame.timestamp_s, tracks, cfg, entry_line, exit_line, previous, seen_in, seen_out)
        rows.extend(aggregator.add(FrameMetrics(frame.timestamp_s, occupancy, inflow, outflow, avg_speed, stagnation, frozenset(inside_ids))))
        post_ms = (time.perf_counter() - post_start) * 1000.0
        detect_total_ms += detect_ms
        track_total_ms += track_ms
        post_total_ms += post_ms

    rows.extend(aggregator.flush())
    metrics_path = _artifact_path(cfg, "metrics", "csv")
    # Persist metrics CSV as the canonical handoff artefact to forecast/recommend.
    _write_csv(metrics_path, ["timestamp_start", "timestamp_end", "occupancy", "inflow", "outflow", "avg_speed", "stagnation_ratio", "unique_persons"], rows)
    elapsed_s = time.perf_counter() - start
    effective_fps = processed_frames / elapsed_s if elapsed_s > 0 else 0.0
    latency_path = _artifact_path(cfg, "latency_profile", "json")
    # Persist latency profile for reproducibility and report-side performance notes.
    _write_json(
        latency_path,
        build_latency_profile_payload(
            config_path=Path(args.config).resolve(),
            input_video_path=cfg.input_video_path,
            processed_frames=processed_frames,
            elapsed_s=elapsed_s,
            effective_fps=effective_fps,
            breakdown=LatencyBreakdown(0.0, detect_total_ms, track_total_ms, post_total_ms),
        ),
    )
    print(f"[QueueFlow] Metrics CSV written to: {metrics_path}")
    return 0


def run_forecast_main(argv: list[str] | None = None) -> int:
    # Chapter 4.6 implementation entry:
    # metrics -> binning -> rate estimation -> scenario projections.
    parser = argparse.ArgumentParser(description="QueueFlow projection forecast")
    parser.add_argument("--config", required=True)
    parser.add_argument("--metrics-input-path", default=None)
    args = parser.parse_args(argv)
    cfg = load_config(args.config)
    metrics_path = Path(args.metrics_input_path).resolve() if args.metrics_input_path else _artifact_path(cfg, "metrics", "csv")
    if not metrics_path.exists():
        raise SystemExit(f"metrics CSV not found: {metrics_path}")

    metrics = _float_rows(metrics_path)
    if not metrics:
        warn("forecast_no_data", metrics_path=str(metrics_path))
        return 2

    # Projection step is configurable to match demonstration/report horizon granularity.
    step_seconds = cfg.projection_step_seconds
    binned_rows = bin_metrics_rows(metrics, bin_seconds=step_seconds)
    _write_csv(_artifact_path(cfg, "binned_metrics", "csv"), ["timestamp_start", "timestamp_end", "occupancy", "inflow", "outflow", "avg_speed", "stagnation_ratio"], binned_rows)
    rates = estimate_rates_from_windows(metrics, window_seconds=cfg.window_seconds, lookback_seconds=cfg.rate_estimation_window_seconds)
    current_occupancy = float(metrics[-1].get("occupancy", 0.0))
    horizon_seconds = cfg.forecast_horizon_minutes * 60
    # Base scenario plus "busy" and "relief" multipliers provide interpretable
    # what-if envelopes for short-term operational planning.
    base = project_queue(n0=current_occupancy, lambda_in_per_s=rates.lambda_in_per_s, mu_out_per_s=rates.mu_out_per_s, horizon_seconds=horizon_seconds, step_seconds=step_seconds)
    busy = project_queue(n0=current_occupancy, lambda_in_per_s=rates.lambda_in_per_s * cfg.scenario_busy_lambda_multiplier, mu_out_per_s=rates.mu_out_per_s, horizon_seconds=horizon_seconds, step_seconds=step_seconds)
    relief = project_queue(n0=current_occupancy, lambda_in_per_s=rates.lambda_in_per_s, mu_out_per_s=rates.mu_out_per_s * cfg.scenario_relief_mu_multiplier, horizon_seconds=horizon_seconds, step_seconds=step_seconds)
    last_end = float(metrics[-1].get("timestamp_end", 0.0))
    forecast_rows = []
    for index, row in enumerate(base):
        forecast_rows.append(
            {
                "horizon_step": index + 1,
                "timestamp_start": last_end + row["timestamp_start"],
                "timestamp_end": last_end + row["timestamp_end"],
                "occupancy_pred": row["occupancy_pred"],
                "inflow_pred": rates.lambda_in_per_s * step_seconds,
                "outflow_pred": rates.mu_out_per_s * step_seconds,
                "occupancy_pred_busy": busy[index]["occupancy_pred"],
                "occupancy_pred_relief": relief[index]["occupancy_pred"],
            }
        )
    output_path = _artifact_path(cfg, "forecast", "csv")
    _write_csv(output_path, ["horizon_step", "timestamp_start", "timestamp_end", "occupancy_pred", "inflow_pred", "outflow_pred", "occupancy_pred_busy", "occupancy_pred_relief"], forecast_rows)
    print(f"[QueueFlow] Forecast CSV written to: {output_path}")
    return 0


def recommend_main(argv: list[str] | None = None) -> int:
    # Convert forecast outputs into transparent rule-based actions that are easy
    # to communicate in operator-facing and dissertation contexts.
    parser = argparse.ArgumentParser(description="QueueFlow recommendations")
    parser.add_argument("--config", required=True)
    parser.add_argument("--metrics-input-path", default=None)
    args = parser.parse_args(argv)
    cfg = load_config(args.config)
    metrics_path = Path(args.metrics_input_path).resolve() if args.metrics_input_path else _artifact_path(cfg, "metrics", "csv")
    forecast_path = _artifact_path(cfg, "forecast", "csv")
    if not metrics_path.exists() or not forecast_path.exists():
        raise SystemExit("metrics/forecast CSV not found (run the pipeline first)")

    current_row = _rows(metrics_path)[-1]
    forecast_rows = _float_rows(forecast_path)
    events = generate_recommendations(
        current_time_s=float(current_row.get("timestamp_end", 0.0)),
        current_occupancy=float(current_row.get("occupancy", 0.0)),
        current_stagnation_ratio=float(current_row.get("stagnation_ratio", 0.0)),
        forecast_rows=forecast_rows,
        occupancy_high_threshold=cfg.recommend_occupancy_high_threshold,
        net_inflow_threshold=cfg.recommend_net_inflow_threshold,
        stagnation_threshold=cfg.recommend_stagnation_threshold,
        persistence_steps=cfg.recommend_persistence_steps,
    )
    json_path = _artifact_path(cfg, "recommendations", "json")
    csv_path = _artifact_path(cfg, "recommendations", "csv")
    # Persist both machine-readable JSON and compact CSV summaries.
    _write_json(json_path, {"video_id": cfg.input_video_path.stem, "current": current_row, "events": [asdict(event) for event in events]})
    _write_csv(csv_path, ["event_time_s", "horizon_step", "trigger_type", "recommended_action", "reason"], [{"event_time_s": event.event_time_s, "horizon_step": event.horizon_step, "trigger_type": event.trigger_type, "recommended_action": event.recommended_action, "reason": event.reason} for event in events])
    print(f"[QueueFlow] Recommendations written to: {json_path}")
    return 0


CommandHandler = Callable[[list[str] | None], int]


_PIPELINE_COMMANDS: dict[str, CommandHandler] = {
    "vision": run_vision_pipeline_main,
    "forecast": run_forecast_main,
    "recommend": recommend_main,
}

_REVIEW_COMMANDS: dict[str, CommandHandler] = {
    "sanity": sanity_check_main,
    "qc": inspect_video_qc_main,
    "preview": preview_overlay_main,
}


def _pipeline_usage() -> str:
    return (
        "Usage: python -m src.app_core pipeline <vision|forecast|recommend> [args...]\n"
        "Examples:\n"
        "  python -m src.app_core pipeline vision --config configs/mobile_cam1.yaml\n"
        "  python -m src.app_core pipeline forecast --config configs/mobile_cam1.yaml\n"
        "  python -m src.app_core pipeline recommend --config configs/mobile_cam1.yaml"
    )


def _review_usage() -> str:
    return (
        "Usage: python -m src.app_core review <sanity|qc|preview> [args...]\n"
        "Examples:\n"
        "  python -m src.app_core review sanity --config configs/mobile_cam1.yaml\n"
        "  python -m src.app_core review qc --config configs/mobile_cam1.yaml\n"
        "  python -m src.app_core review preview --config configs/mobile_cam1.yaml --max-seconds 10"
    )


def _root_usage() -> str:
    return (
        "Usage: python -m src.app_core <pipeline|review> <command> [args...]\n"
        "Groups:\n"
        "  pipeline  vision | forecast | recommend\n"
        "  review    sanity | qc | preview"
    )


def _dispatch_group(argv: list[str], *, group_name: str, commands: dict[str, CommandHandler], usage: str) -> int:
    # Shared command-dispatch helper keeps CLI behavior consistent across review
    # and pipeline groups.
    if not argv:
        print(usage, file=sys.stderr)
        return 2

    command = argv[0].strip().lower()
    handler = commands.get(command)
    if handler is None:
        print(f"Unknown {group_name} command: {command}", file=sys.stderr)
        print(usage, file=sys.stderr)
        return 2
    return handler(argv[1:])


def main(argv: list[str] | None = None) -> int:
    # Root CLI entry for both methodological groups:
    # review (sanity/qc/preview) and pipeline (vision/forecast/recommend).
    args = list(sys.argv[1:] if argv is None else argv)
    if not args:
        print(_root_usage(), file=sys.stderr)
        return 2

    group = args[0].strip().lower()
    remainder = args[1:]
    if group == "pipeline":
        return _dispatch_group(remainder, group_name="pipeline", commands=_PIPELINE_COMMANDS, usage=_pipeline_usage())
    if group == "review":
        return _dispatch_group(remainder, group_name="review", commands=_REVIEW_COMMANDS, usage=_review_usage())

    print(f"Unknown command group: {group}", file=sys.stderr)
    print(_root_usage(), file=sys.stderr)
    return 2


if __name__ == "__main__":
    raise SystemExit(main())
