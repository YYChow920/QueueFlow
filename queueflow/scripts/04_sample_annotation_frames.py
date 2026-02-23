from __future__ import annotations

import argparse
import csv
import sys
from pathlib import Path

# Allow running from repo root
sys.path.append(str(Path(__file__).resolve().parents[1] / "src"))

import cv2

from utils.config import load_config
from utils.logging import error, info, setup_logging


MANIFEST_COLUMNS = [
    "image_file",
    "timestamp_s",
    "frame_index",
    "roi_occupancy_manual",
    "queue_state",
    "notes",
]


def _resize_keep_aspect(frame_bgr, resize_width: int | None):
    if resize_width is None:
        return frame_bgr
    h, w = frame_bgr.shape[:2]
    if w == resize_width:
        return frame_bgr
    scale = resize_width / float(w)
    new_h = max(1, int(round(h * scale)))
    return cv2.resize(frame_bgr, (resize_width, new_h), interpolation=cv2.INTER_LINEAR)


def main() -> int:
    parser = argparse.ArgumentParser(description="Sample frames for manual annotation (occupancy counts)")
    parser.add_argument("--config", required=True)
    parser.add_argument("--every-seconds", type=float, default=10.0)
    parser.add_argument("--max-frames", type=int, default=200)
    parser.add_argument("--start-seconds", type=float, default=0.0)
    parser.add_argument("--end-seconds", type=float, default=None)
    args = parser.parse_args()

    setup_logging()

    try:
        if args.every_seconds <= 0:
            raise ValueError("--every-seconds must be > 0")
        if args.max_frames <= 0:
            raise ValueError("--max-frames must be > 0")
        if args.start_seconds < 0:
            raise ValueError("--start-seconds must be >= 0")

        cfg = load_config(args.config)
        cfg.output_dir.mkdir(parents=True, exist_ok=True)

        video_id = cfg.input_video_path.stem
        base_dir = cfg.output_dir / "annotations" / video_id
        frames_dir = base_dir / "frames"
        frames_dir.mkdir(parents=True, exist_ok=True)
        manifest_path = base_dir / "manual_labels.csv"

        cap = cv2.VideoCapture(str(cfg.input_video_path))
        if not cap.isOpened():
            raise FileNotFoundError(f"Failed to open video: {cfg.input_video_path}")

        fps = float(cap.get(cv2.CAP_PROP_FPS) or 0.0)
        if fps <= 0:
            fps = 30.0
        total_frames = int(cap.get(cv2.CAP_PROP_FRAME_COUNT) or 0)
        duration_s = (total_frames / fps) if total_frames > 0 else None

        end_s = args.end_seconds
        if end_s is None and duration_s is not None:
            end_s = duration_s

        t = float(args.start_seconds)
        sampled = 0
        written_rows = 0

        with manifest_path.open("w", newline="", encoding="utf-8") as f:
            writer = csv.DictWriter(f, fieldnames=MANIFEST_COLUMNS)
            writer.writeheader()

            while sampled < args.max_frames:
                if end_s is not None and t > end_s:
                    break

                frame_index = int(round(t * fps))
                if total_frames > 0 and frame_index >= total_frames:
                    break

                cap.set(cv2.CAP_PROP_POS_FRAMES, frame_index)
                ok, frame = cap.read()
                if not ok:
                    break

                frame = _resize_keep_aspect(frame, cfg.resize_width)
                out_name = f"{video_id}_t{t:010.3f}_f{frame_index:09d}.jpg"
                out_path = frames_dir / out_name
                cv2.imwrite(str(out_path), frame)

                writer.writerow(
                    {
                        "image_file": str(out_path.relative_to(base_dir)),
                        "timestamp_s": f"{t:.3f}",
                        "frame_index": str(frame_index),
                        "roi_occupancy_manual": "",
                        "queue_state": "",
                        "notes": "",
                    }
                )
                written_rows += 1

                sampled += 1
                t += float(args.every_seconds)

        cap.release()

        info(
            "annotation_frames_sampled",
            video=str(cfg.input_video_path),
            output_dir=str(base_dir),
            frames_dir=str(frames_dir),
            manifest=str(manifest_path),
            rows=written_rows,
        )
        print(f"[QueueFlow] Annotation frames written to: {frames_dir}")
        print(f"[QueueFlow] Manifest CSV written to: {manifest_path}")
        return 0

    except Exception as e:  # noqa: BLE001
        error("sample_annotation_frames_failed", error=str(e))
        print(f"[QueueFlow] ERROR: {e}", file=sys.stderr)
        return 2


if __name__ == "__main__":
    raise SystemExit(main())
