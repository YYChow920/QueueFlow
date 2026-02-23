from __future__ import annotations

import argparse
import csv
import time
import sys
from pathlib import Path

# Allow running from repo root
sys.path.append(str(Path(__file__).resolve().parents[1] / "src"))

from ingest.video_reader import VideoReader
from timeseries.aggregator import FrameMetrics, WindowAggregator
from utils.config import load_config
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
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", required=True)
    args = parser.parse_args()

    setup_logging()

    try:
        cfg = load_config(args.config)
        cfg.output_dir.mkdir(parents=True, exist_ok=True)

        video_id = cfg.input_video_path.stem
        out_csv = cfg.output_dir / f"metrics_{video_id}.csv"

        detector = YOLOv8PersonDetector(model_name=cfg.detector_weights_path, conf_threshold=0.25)
        tracker = ByteTrackTracker(frame_rate=max(1, int(round(cfg.frame_sample_fps))))

        entry = Line(cfg.entry_line[0], cfg.entry_line[1])
        exit_ = Line(cfg.exit_line[0], cfg.exit_line[1])
        roi = cfg.roi_polygon

        reader = VideoReader(
            cfg.input_video_path,
            sample_fps=cfg.frame_sample_fps,
            resize_width=cfg.resize_width,
        )
        aggregator = WindowAggregator(window_seconds=cfg.window_seconds)

        prev_center: dict[int, tuple[float, float]] = {}
        prev_ts: dict[int, float] = {}

        start_t = time.perf_counter()
        processed_frames = 0
        written_rows = 0

        with out_csv.open("w", newline="", encoding="utf-8") as f:
            writer = csv.DictWriter(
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
            writer.writeheader()

            for vf in reader:
                det = detector.detect(vf.image_bgr)
                tracks = tracker.update(det)

                occupancy = 0
                inflow = 0
                outflow = 0

                speeds: list[float] = []
                stagnation_count = 0

                for trk in tracks:
                    center = _bbox_center(trk.xyxy)
                    if point_in_polygon(center, roi):
                        occupancy += 1

                    if trk.track_id in prev_center:
                        p0 = prev_center[trk.track_id]
                        t0 = prev_ts.get(trk.track_id, vf.timestamp_s)
                        dt = vf.timestamp_s - t0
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
                    prev_ts[trk.track_id] = vf.timestamp_s

                avg_speed = sum(speeds) / len(speeds) if speeds else 0.0
                stagnation_ratio = (stagnation_count / len(speeds)) if speeds else 0.0

                frame_metrics = FrameMetrics(
                    timestamp_s=vf.timestamp_s,
                    occupancy=occupancy,
                    inflow=inflow,
                    outflow=outflow,
                    avg_speed=avg_speed,
                    stagnation_ratio=stagnation_ratio,
                )

                rows = aggregator.add(frame_metrics)
                for row in rows:
                    writer.writerow(row)
                    written_rows += 1

                processed_frames += 1

            for row in aggregator.flush():
                writer.writerow(row)
                written_rows += 1

        elapsed = time.perf_counter() - start_t
        fps = (processed_frames / elapsed) if elapsed > 0 else 0.0
        info(
            "vision_pipeline_done",
            video=str(cfg.input_video_path),
            out_csv=str(out_csv),
            processed_frames=processed_frames,
            elapsed_s=round(elapsed, 3),
            effective_fps=round(fps, 3),
            windows_written=written_rows,
        )
        print(f"[QueueFlow] Metrics CSV written to: {out_csv}")
        return 0
    except Exception as e:  # noqa: BLE001
        error("vision_pipeline_failed", error=str(e))
        print(f"[QueueFlow] ERROR: {e}", file=sys.stderr)
        return 2


if __name__ == "__main__":
    raise SystemExit(main())
