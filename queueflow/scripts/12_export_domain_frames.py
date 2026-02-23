from __future__ import annotations

import argparse
import csv
from pathlib import Path

import cv2


def _mkdir(p: Path) -> None:
    p.mkdir(parents=True, exist_ok=True)


def main() -> int:
    parser = argparse.ArgumentParser(description="Export frames from a mobile clip for domain tuning")
    parser.add_argument("--video", type=Path, required=True, help="Path to input video (mobile clip)")
    parser.add_argument("--out-dir", type=Path, required=True, help="Output directory for exported frames")
    parser.add_argument("--every-seconds", type=float, default=1.0, help="Sampling interval in seconds")
    parser.add_argument("--start-seconds", type=float, default=0.0)
    parser.add_argument("--end-seconds", type=float, default=None)
    parser.add_argument("--max-frames", type=int, default=500)
    parser.add_argument("--resize-width", type=int, default=None, help="Optional resize width (keep aspect)")
    args = parser.parse_args()

    video_path = args.video.expanduser().resolve()
    if not video_path.exists():
        raise SystemExit(f"Video not found: {video_path}")

    out_dir = args.out_dir.expanduser().resolve()
    frames_dir = out_dir / "frames"
    _mkdir(frames_dir)

    cap = cv2.VideoCapture(str(video_path))
    if not cap.isOpened():
        raise SystemExit(f"Failed to open video: {video_path}")

    fps = cap.get(cv2.CAP_PROP_FPS)
    fps = fps if fps and fps > 0 else 30.0

    every_s = max(0.01, float(args.every_seconds))
    step_frames = max(1, int(round(every_s * fps)))

    start_s = max(0.0, float(args.start_seconds))
    start_frame = int(round(start_s * fps))

    end_s = args.end_seconds
    end_frame = None if end_s is None else int(round(float(end_s) * fps))

    cap.set(cv2.CAP_PROP_POS_FRAMES, start_frame)

    manifest_path = out_dir / "manifest.csv"
    with manifest_path.open("w", encoding="utf-8", newline="") as f:
        writer = csv.DictWriter(
            f,
            fieldnames=["image_file", "timestamp_s", "frame_index"],
        )
        writer.writeheader()

        written = 0
        frame_index = start_frame

        while written < int(args.max_frames):
            if end_frame is not None and frame_index > end_frame:
                break

            ok, frame = cap.read()
            if not ok or frame is None:
                break

            ts_s = cap.get(cv2.CAP_PROP_POS_MSEC) / 1000.0

            if args.resize_width is not None and args.resize_width > 0:
                h, w = frame.shape[:2]
                scale = float(args.resize_width) / float(w)
                new_h = max(1, int(round(h * scale)))
                frame = cv2.resize(frame, (int(args.resize_width), new_h), interpolation=cv2.INTER_LINEAR)

            img_name = f"frame_{frame_index:06d}.jpg"
            img_path = frames_dir / img_name
            cv2.imwrite(str(img_path), frame)

            writer.writerow({"image_file": f"frames/{img_name}", "timestamp_s": f"{ts_s:.3f}", "frame_index": str(frame_index)})

            written += 1

            # Seek to next sampled frame
            frame_index += step_frames
            cap.set(cv2.CAP_PROP_POS_FRAMES, frame_index)

    print("[QueueFlow] Domain frames exported")
    print(f"- video: {video_path}")
    print(f"- out_dir: {out_dir}")
    print(f"- frames_dir: {frames_dir}")
    print(f"- manifest: {manifest_path}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
