from __future__ import annotations

import argparse
import json
import time
import sys
from pathlib import Path

# Allow running from repo root
sys.path.append(str(Path(__file__).resolve().parents[1] / "src"))

import cv2

from timeseries.aggregator import FrameMetrics, WindowAggregator
from utils.config import load_config
from utils.latency_profile import LatencyBreakdown, build_latency_profile_payload
from utils.logging import error, info, setup_logging
from vision.detector import YOLOv8PersonDetector
from vision.line_counter import Line, crossed_line
from vision.motion_features import euclidean_distance
from vision.roi import point_in_polygon
from vision.tracker import ByteTrackTracker


def _bbox_center(xyxy) -> tuple[float, float]:
    x1, y1, x2, y2 = [float(v) for v in xyxy]
    return ((x1 + x2) / 2.0, (y1 + y2) / 2.0)


def main() -> int:
    parser = argparse.ArgumentParser(description="Profile end-to-end vision latency (decode+detect+track+postprocess)")
    parser.add_argument("--config", required=True)
    parser.add_argument("--max-seconds", type=float, default=10.0)
    parser.add_argument("--max-frames", type=int, default=None)
    parser.add_argument(
        "--out-json",
        default=None,
        help="Optional output path. Default: <output_dir>/eval/latency_profile_<video_id>.json",
    )
    args = parser.parse_args()

    setup_logging()

    try:
        cfg = load_config(args.config)
        cfg.output_dir.mkdir(parents=True, exist_ok=True)

        video_id = cfg.input_video_path.stem
        out_json = (
            Path(args.out_json).expanduser().resolve()
            if args.out_json
            else (cfg.output_dir / "eval" / f"latency_profile_{video_id}.json").resolve()
        )
        out_json.parent.mkdir(parents=True, exist_ok=True)

        cap = cv2.VideoCapture(str(cfg.input_video_path))
        if not cap.isOpened():
            raise FileNotFoundError(f"Failed to open video: {cfg.input_video_path}")

        fps = float(cap.get(cv2.CAP_PROP_FPS) or 0.0)
        video_fps = fps if fps > 0 else 30.0
        sample_every_n = max(1, int(round(video_fps / float(cfg.frame_sample_fps))))

        detector = YOLOv8PersonDetector(model_name=cfg.detector_weights_path, conf_threshold=0.25)
        tracker = ByteTrackTracker(frame_rate=max(1, int(round(cfg.frame_sample_fps))))

        entry = Line(cfg.entry_line[0], cfg.entry_line[1])
        exit_ = Line(cfg.exit_line[0], cfg.exit_line[1])
        aggregator = WindowAggregator(window_seconds=cfg.window_seconds)

        prev_center: dict[int, tuple[float, float]] = {}
        prev_ts: dict[int, float] = {}

        t_decode = 0.0
        t_detect = 0.0
        t_track = 0.0
        t_post = 0.0

        processed_frames = 0
        frame_index = 0

        start_t = time.perf_counter()
        try:
            while True:
                if args.max_frames is not None and processed_frames >= args.max_frames:
                    break

                t0 = time.perf_counter()
                ok, frame = cap.read()
                t_decode += time.perf_counter() - t0
                if not ok:
                    break

                if frame_index % sample_every_n != 0:
                    frame_index += 1
                    continue

                if cfg.resize_width is not None:
                    t0 = time.perf_counter()
                    h, w = frame.shape[:2]
                    if w != cfg.resize_width:
                        scale = cfg.resize_width / float(w)
                        new_h = max(1, int(round(h * scale)))
                        frame = cv2.resize(frame, (cfg.resize_width, new_h), interpolation=cv2.INTER_LINEAR)
                    t_decode += time.perf_counter() - t0

                timestamp_s = frame_index / video_fps
                if timestamp_s > float(args.max_seconds):
                    break

                t0 = time.perf_counter()
                det = detector.detect(frame)
                t_detect += time.perf_counter() - t0

                t0 = time.perf_counter()
                tracks = tracker.update(det)
                t_track += time.perf_counter() - t0

                t0 = time.perf_counter()
                occupancy = 0
                inflow = 0
                outflow = 0

                speeds: list[float] = []
                stagnation_count = 0

                for trk in tracks:
                    center = _bbox_center(trk.xyxy)
                    if point_in_polygon(center, cfg.roi_polygon):
                        occupancy += 1

                    if trk.track_id in prev_center:
                        p0 = prev_center[trk.track_id]
                        tprev = prev_ts.get(trk.track_id, timestamp_s)
                        dt = timestamp_s - tprev
                        if dt > 1e-6:
                            spd = euclidean_distance(p0, center) / dt
                            speeds.append(spd)
                            if spd < cfg.stagnation_speed_threshold_px_s:
                                stagnation_count += 1

                        if crossed_line(entry, p0, center, direction=cfg.entry_direction):
                            inflow += 1
                        if crossed_line(exit_, p0, center, direction=cfg.exit_direction):
                            outflow += 1

                    prev_center[trk.track_id] = center
                    prev_ts[trk.track_id] = timestamp_s

                avg_speed = sum(speeds) / len(speeds) if speeds else 0.0
                stagnation_ratio = (stagnation_count / len(speeds)) if speeds else 0.0

                frame_metrics = FrameMetrics(
                    timestamp_s=timestamp_s,
                    occupancy=occupancy,
                    inflow=inflow,
                    outflow=outflow,
                    avg_speed=avg_speed,
                    stagnation_ratio=stagnation_ratio,
                )
                aggregator.add(frame_metrics)
                t_post += time.perf_counter() - t0

                processed_frames += 1
                frame_index += 1

        finally:
            cap.release()

        # Flush aggregator to include any buffered computation time (usually tiny).
        t0 = time.perf_counter()
        aggregator.flush()
        t_post += time.perf_counter() - t0

        elapsed = time.perf_counter() - start_t
        eff_fps = (processed_frames / elapsed) if elapsed > 0 else 0.0

        payload = build_latency_profile_payload(
            config_path=Path(args.config).expanduser().resolve(),
            input_video_path=cfg.input_video_path,
            processed_frames=processed_frames,
            elapsed_s=elapsed,
            effective_fps=eff_fps,
            breakdown=LatencyBreakdown(
                decode_resize_ms=1000.0 * t_decode,
                detect_ms=1000.0 * t_detect,
                track_ms=1000.0 * t_track,
                postprocess_ms=1000.0 * t_post,
            ),
            notes="End-to-end timing for sampled frames only.",
        )
        out_json.write_text(json.dumps(payload, indent=2) + "\n", encoding="utf-8")

        info(
            "latency_profile_done",
            out_json=str(out_json),
            processed_frames=processed_frames,
            elapsed_s=round(elapsed, 3),
            effective_fps=round(eff_fps, 3),
        )
        print(f"[QueueFlow] Latency profile written to: {out_json}")
        return 0

    except Exception as e:  # noqa: BLE001
        error("latency_profile_failed", error=str(e))
        print(f"[QueueFlow] ERROR: {e}", file=sys.stderr)
        return 2


if __name__ == "__main__":
    raise SystemExit(main())
