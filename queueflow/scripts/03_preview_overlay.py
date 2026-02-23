from __future__ import annotations

import argparse
import time
import sys
from pathlib import Path

# Allow running from repo root
sys.path.append(str(Path(__file__).resolve().parents[1] / "src"))

import cv2
import numpy as np

from ingest.video_reader import VideoReader
from utils.config import load_config
from utils.logging import error, info, setup_logging
from vision.detector import YOLOv8PersonDetector
from vision.line_counter import Line, crossed_line
from vision.motion_features import euclidean_distance
from vision.roi import point_in_polygon
from vision.tracker import ByteTrackTracker


def _bbox_center(xyxy: np.ndarray) -> tuple[float, float]:
    x1, y1, x2, y2 = [float(v) for v in xyxy]
    return ((x1 + x2) / 2.0, (y1 + y2) / 2.0)


def _draw_polygon(img: np.ndarray, polygon: list[tuple[float, float]], color: tuple[int, int, int]) -> None:
    pts = np.array([[int(x), int(y)] for x, y in polygon], dtype=np.int32).reshape((-1, 1, 2))
    cv2.polylines(img, [pts], isClosed=True, color=color, thickness=2)


def _draw_line(img: np.ndarray, p1: tuple[float, float], p2: tuple[float, float], color: tuple[int, int, int], label: str) -> None:
    a = (int(p1[0]), int(p1[1]))
    b = (int(p2[0]), int(p2[1]))
    cv2.line(img, a, b, color, 2)
    cv2.putText(img, label, a, cv2.FONT_HERSHEY_SIMPLEX, 0.7, color, 2, cv2.LINE_AA)


def _draw_text_block(img: np.ndarray, lines: list[str], origin: tuple[int, int] = (20, 30)) -> None:
    x, y = origin
    for i, line in enumerate(lines):
        yy = y + i * 24
        cv2.putText(img, line, (x, yy), cv2.FONT_HERSHEY_SIMPLEX, 0.65, (0, 0, 0), 4, cv2.LINE_AA)
        cv2.putText(img, line, (x, yy), cv2.FONT_HERSHEY_SIMPLEX, 0.65, (255, 255, 255), 2, cv2.LINE_AA)


def main() -> int:
    parser = argparse.ArgumentParser(description="Export an annotated preview clip for ROI/line sanity checks")
    parser.add_argument("--config", required=True)
    parser.add_argument("--max-seconds", type=float, default=10.0)
    parser.add_argument(
        "--force",
        action="store_true",
        help="Write preview video even if config sets save_preview_video=false",
    )
    args = parser.parse_args()

    setup_logging()

    try:
        cfg = load_config(args.config)
        cfg.output_dir.mkdir(parents=True, exist_ok=True)

        if not cfg.save_preview_video and not args.force:
            print(
                "[QueueFlow] Preview overlay disabled by config (save_preview_video=false). "
                "Use --force to override.",
                file=sys.stderr,
            )
            return 2

        video_id = cfg.input_video_path.stem
        out_path = cfg.output_dir / f"preview_{video_id}.mp4"

        detector = YOLOv8PersonDetector(model_name=cfg.detector_weights_path, conf_threshold=0.25)
        tracker = ByteTrackTracker(frame_rate=max(1, int(round(cfg.frame_sample_fps))))

        entry = Line(cfg.entry_line[0], cfg.entry_line[1])
        exit_ = Line(cfg.exit_line[0], cfg.exit_line[1])

        reader = VideoReader(cfg.input_video_path, sample_fps=cfg.frame_sample_fps, resize_width=cfg.resize_width)

        prev_center: dict[int, tuple[float, float]] = {}
        prev_ts: dict[int, float] = {}

        writer: cv2.VideoWriter | None = None
        start_wall = time.perf_counter()
        processed = 0

        for vf in reader:
            if vf.timestamp_s > args.max_seconds:
                break

            frame = vf.image_bgr.copy()

            det = detector.detect(frame)
            tracks = tracker.update(det)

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

                # draw bbox + id
                x1, y1, x2, y2 = [int(v) for v in trk.xyxy]
                cv2.rectangle(frame, (x1, y1), (x2, y2), (0, 255, 255), 2)
                cv2.putText(
                    frame,
                    f"id={trk.track_id}",
                    (x1, max(0, y1 - 6)),
                    cv2.FONT_HERSHEY_SIMPLEX,
                    0.6,
                    (0, 255, 255),
                    2,
                    cv2.LINE_AA,
                )

            avg_speed = sum(speeds) / len(speeds) if speeds else 0.0
            stagnation_ratio = (stagnation_count / len(speeds)) if speeds else 0.0

            # draw ROI + lines
            _draw_polygon(frame, cfg.roi_polygon, (0, 255, 0))
            _draw_line(frame, cfg.entry_line[0], cfg.entry_line[1], (255, 0, 0), f"ENTRY ({cfg.entry_direction})")
            _draw_line(frame, cfg.exit_line[0], cfg.exit_line[1], (0, 0, 255), f"EXIT ({cfg.exit_direction})")

            _draw_text_block(
                frame,
                [
                    f"t={vf.timestamp_s:.2f}s frame={vf.frame_index}",
                    f"occupancy={occupancy}",
                    f"inflow={inflow} outflow={outflow}",
                    f"avg_speed={avg_speed:.1f}px/s",
                    f"stagnation_ratio={stagnation_ratio:.2f}",
                ],
            )

            if writer is None:
                h, w = frame.shape[:2]
                fourcc = cv2.VideoWriter_fourcc(*"mp4v")
                writer = cv2.VideoWriter(str(out_path), fourcc, float(cfg.frame_sample_fps), (w, h))
                if not writer.isOpened():
                    raise RuntimeError(f"Failed to open VideoWriter: {out_path}")

            writer.write(frame)
            processed += 1

        if writer is not None:
            writer.release()

        elapsed = time.perf_counter() - start_wall
        info(
            "preview_overlay_done",
            out_video=str(out_path),
            processed_frames=processed,
            elapsed_s=round(elapsed, 3),
        )
        print(f"[QueueFlow] Preview video written to: {out_path}")
        return 0

    except Exception as e:  # noqa: BLE001
        error("preview_overlay_failed", error=str(e))
        print(f"[QueueFlow] ERROR: {e}", file=sys.stderr)
        return 2


if __name__ == "__main__":
    raise SystemExit(main())
