#!/usr/bin/env python3
"""Export the first frame of the configured input video.

Purpose:
- Provide a stable image for ROI/line calibration without scrubbing video manually.

Output:
- Writes <output_dir>/first_frame.jpg by default.

Example:
- python scripts/02_export_first_frame.py --config configs/mobile_cam1.yaml
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

import cv2

# Allow running from repo root
sys.path.append(str(Path(__file__).resolve().parents[1] / "src"))

from utils.config import load_config


def _parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(description="Export first frame for calibration")
    p.add_argument("--config", required=True, help="Path to YAML config")
    p.add_argument(
        "--out",
        default=None,
        help=(
            "Optional output path. If omitted, writes to <output_dir>/first_frame.jpg"
        ),
    )
    return p.parse_args()


def main() -> int:
    args = _parse_args()

    cfg = load_config(args.config)
    video_path = Path(cfg.input_video_path)
    if not video_path.exists():
        raise FileNotFoundError(f"input_video_path not found: {video_path}")

    out_path = Path(args.out) if args.out else (Path(cfg.output_dir) / "first_frame.jpg")
    out_path.parent.mkdir(parents=True, exist_ok=True)

    cap = cv2.VideoCapture(str(video_path))
    if not cap.isOpened():
        raise RuntimeError(f"Failed to open video: {video_path}")

    ok, frame = cap.read()
    cap.release()

    if not ok or frame is None:
        raise RuntimeError(f"Failed to read first frame from: {video_path}")

    ok = cv2.imwrite(str(out_path), frame)
    if not ok:
        raise RuntimeError(f"Failed to write image: {out_path}")

    print(f"Wrote: {out_path}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
