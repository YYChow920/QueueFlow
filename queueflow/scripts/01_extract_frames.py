from __future__ import annotations

import argparse
import os
import sys
from pathlib import Path

# Allow running from repo root
sys.path.append(str(Path(__file__).resolve().parents[1] / "src"))

import cv2

from utils.config import load_config
from utils.logging import log_event, setup_logging
from ingest.video_reader import VideoReader


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", required=True)
    parser.add_argument("--num-frames", type=int, default=5)
    args = parser.parse_args()

    setup_logging()
    cfg = load_config(args.config)

    out_dir = Path(cfg.output_dir) / "frames"
    out_dir.mkdir(parents=True, exist_ok=True)

    reader = VideoReader(cfg.input_video_path, sample_fps=cfg.frame_sample_fps, resize_width=cfg.resize_width)

    saved = 0
    for vf in reader:
        out_path = out_dir / f"frame_{vf.frame_index:06d}.jpg"
        cv2.imwrite(str(out_path), vf.image_bgr)
        saved += 1
        if saved >= args.num_frames:
            break

    log_event(20, "extract_frames_done", out_dir=str(out_dir), saved=saved)
    print(f"[QueueFlow] Frames written to: {out_dir}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
