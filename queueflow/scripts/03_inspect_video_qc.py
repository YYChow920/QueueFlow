#!/usr/bin/env python3
"""Inspect a handheld clip for basic QC signals and save a reproducible JSON report.

This is intentionally lightweight and thesis-friendly:
- Reads video metadata (duration/fps/frame_count/resolution)
- Computes a simple global motion proxy to flag shaky clips
- Recommends config values (window_seconds / forecast_bin_seconds) based on duration

Exit codes:
- 0: video readable (even if warnings)
- 1: cannot read/open video

Example:
- python scripts/03_inspect_video_qc.py --config configs/mobile_cam1.yaml
"""

from __future__ import annotations

import argparse
import json
import math
import sys
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

# Allow running from repo root
sys.path.append(str(Path(__file__).resolve().parents[1] / "src"))

import cv2
import numpy as np

from utils.config import load_config


def _parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(description="QueueFlow mobile clip QC inspector")
    p.add_argument("--config", required=True, help="Path to YAML config")
    p.add_argument(
        "--sample-fps",
        type=float,
        default=1.0,
        help="Sampling rate for motion proxy (frames per second)",
    )
    p.add_argument(
        "--max-seconds",
        type=int,
        default=120,
        help="Max seconds from the start of the clip to inspect",
    )
    p.add_argument(
        "--downscale-width",
        type=int,
        default=320,
        help="Downscale width used for motion estimation",
    )
    return p.parse_args()


def _choose_nearest(value: float, candidates: list[int]) -> int:
    return min(candidates, key=lambda c: abs(c - value))


def _recommended_window_seconds(duration_s: float | None) -> float:
    if duration_s is None:
        return 2.0
    if duration_s < 40:
        return 1.0
    if duration_s < 120:
        return 1.0
    if duration_s < 300:
        return 2.0
    if duration_s < 600:
        return 2.0
    return 3.0


def _recommended_forecast_bin_seconds(duration_s: float | None) -> int:
    # Target ~30 bins from the available clip duration (for stable rates)
    if duration_s is None:
        return 60
    if duration_s <= 0:
        return 60

    target_bin = duration_s / 30.0
    return _choose_nearest(target_bin, [30, 60, 90, 120])


def _read_gray_downscaled(frame_bgr: np.ndarray, downscale_width: int) -> np.ndarray:
    gray = cv2.cvtColor(frame_bgr, cv2.COLOR_BGR2GRAY)
    h, w = gray.shape[:2]
    if w <= 0 or h <= 0:
        return gray.astype(np.float32)

    if downscale_width <= 0 or w <= downscale_width:
        return gray.astype(np.float32)

    scale = downscale_width / float(w)
    new_h = max(1, int(round(h * scale)))
    resized = cv2.resize(gray, (downscale_width, new_h), interpolation=cv2.INTER_AREA)
    return resized.astype(np.float32)


def _estimate_motion_phase_corr(
    cap: cv2.VideoCapture,
    fps: float,
    duration_s: float | None,
    sample_fps: float,
    max_seconds: int,
    downscale_width: int,
) -> dict[str, Any]:
    """Estimate a simple global translation magnitude per sampled step.

    Uses cv2.phaseCorrelate on downscaled grayscale frames.
    """

    if sample_fps <= 0:
        sample_fps = 1.0

    if fps <= 0:
        # Fallback: treat as 30fps for stride purposes (best-effort)
        fps = 30.0

    seconds_to_check = max_seconds
    if duration_s is not None and duration_s > 0:
        seconds_to_check = min(max_seconds, int(math.floor(duration_s)))

    step_frames = max(1, int(round(fps / sample_fps)))

    ok, frame = cap.read()
    if not ok or frame is None:
        return {
            "motion_available": False,
            "reason": "failed_to_read_first_frame",
        }

    prev = _read_gray_downscaled(frame, downscale_width)

    mags: list[float] = []
    shifts: list[tuple[float, float]] = []
    responses: list[float] = []
    samples_total = 0

    # We already consumed frame 0.
    # For each next sample, we skip (step_frames-1) frames by grab(), then read().
    for _ in range(seconds_to_check):
        for _ in range(step_frames - 1):
            if not cap.grab():
                break

        ok, frame = cap.read()
        if not ok or frame is None:
            break

        cur = _read_gray_downscaled(frame, downscale_width)

        # Hanning window improves phase correlation stability
        window = cv2.createHanningWindow((cur.shape[1], cur.shape[0]), cv2.CV_32F)
        (dx, dy), response = cv2.phaseCorrelate(prev, cur, window)
        samples_total += 1

        # Low response usually means the shift estimate is unreliable (e.g., low-texture frames).
        if response < 0.2:
            prev = cur
            continue

        mag = float(math.hypot(dx, dy))
        mags.append(mag)
        shifts.append((float(dx), float(dy)))
        responses.append(float(response))

        prev = cur

    if not mags:
        return {
            "motion_available": False,
            "reason": "insufficient_reliable_samples",
            "samples_total": int(samples_total),
            "samples_kept": 0,
        }

    mean_mag = float(sum(mags) / len(mags))
    median_mag = float(np.median(np.array(mags, dtype=np.float32)))

    down_h, down_w = prev.shape[:2]
    norm_denom = float(max(1, min(down_w, down_h)))
    mean_mag_norm = float(mean_mag / norm_denom)

    # Heuristic: treat >1% of frame min-dimension per second-step as shaky
    shaky = bool(mean_mag_norm > 0.01)

    return {
        "motion_available": True,
        "method": "phase_correlation",
        "sample_fps": float(sample_fps),
        "max_seconds": int(max_seconds),
        "downscale_width": int(downscale_width),
        "samples_total": int(samples_total),
        "samples_used": int(len(mags)),
        "mean_translation_px": mean_mag,
        "median_translation_px": median_mag,
        "mean_translation_norm": mean_mag_norm,
        "mean_response": float(sum(responses) / len(responses)) if responses else None,
        "shaky": shaky,
    }


def main() -> int:
    args = _parse_args()
    cfg = load_config(args.config)

    video_path = Path(cfg.input_video_path)
    if not video_path.exists():
        print(f"[QueueFlow] QC: FAIL - input_video_path not found: {video_path}")
        return 1

    cap = cv2.VideoCapture(str(video_path))
    if not cap.isOpened():
        print(f"[QueueFlow] QC: FAIL - cannot open video: {video_path}")
        return 1

    fps = float(cap.get(cv2.CAP_PROP_FPS) or 0.0)
    frame_count_raw = cap.get(cv2.CAP_PROP_FRAME_COUNT)
    frame_count = int(frame_count_raw) if frame_count_raw and frame_count_raw > 0 else 0
    width = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH) or 0)
    height = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT) or 0)

    duration_s: float | None = None
    if fps > 0 and frame_count > 0:
        duration_s = float(frame_count) / fps

    video_id = Path(cfg.input_video_path).stem

    qc_flags: dict[str, Any] = {
        "too_short": bool(duration_s is not None and duration_s < 120.0),
        "very_short": bool(duration_s is not None and duration_s < 40.0),
    }

    motion = _estimate_motion_phase_corr(
        cap=cap,
        fps=fps,
        duration_s=duration_s,
        sample_fps=float(args.sample_fps),
        max_seconds=int(args.max_seconds),
        downscale_width=int(args.downscale_width),
    )
    cap.release()

    qc_flags["shaky"] = bool(motion.get("motion_available") and motion.get("shaky"))

    recommended = {
        "recommended_window_seconds": _recommended_window_seconds(duration_s),
        "recommended_forecast_bin_seconds": _recommended_forecast_bin_seconds(duration_s),
        "notes": [],
    }

    if qc_flags["very_short"]:
        recommended["notes"].append("very_short: consider nowcast-only + projection scenarios (avoid backtesting).")
    if qc_flags["too_short"]:
        recommended["notes"].append("too_short: consider lowering forecast_bin_seconds to get enough bins (e.g., 30–60s).")
    if qc_flags["shaky"]:
        recommended["notes"].append("shaky: consider more stable filming; tracking/occupancy may be noisy.")

    payload: dict[str, Any] = {
        "ts_utc": datetime.now(timezone.utc).isoformat(),
        "config_path": str(Path(args.config)),
        "video_id": video_id,
        "input_video_path": str(video_path),
        "video_metadata": {
            "fps": fps,
            "frame_count": frame_count,
            "duration_seconds": duration_s,
            "resolution": {"width": width, "height": height},
        },
        "qc_flags": qc_flags,
        "motion_proxy": motion,
        "recommended_settings": recommended,
    }

    out_dir = Path(cfg.output_dir) / "qc"
    out_dir.mkdir(parents=True, exist_ok=True)
    out_path = out_dir / f"video_qc_{video_id}.json"
    out_path.write_text(json.dumps(payload, ensure_ascii=False, indent=2), encoding="utf-8")

    # Human-friendly console output
    print("[QueueFlow] QC Inspector")
    print(f"- video_id: {video_id}")
    print(f"- path: {video_path}")
    print(f"- fps: {fps:.3f}" if fps > 0 else "- fps: (unknown)")
    print(f"- frame_count: {frame_count}" if frame_count > 0 else "- frame_count: (unknown)")
    if duration_s is not None:
        print(f"- duration_seconds: {duration_s:.2f}")
    else:
        print("- duration_seconds: (unknown)")
    print(f"- resolution: {width}x{height}")

    print("[QueueFlow] QC Flags")
    for k in ["very_short", "too_short", "shaky"]:
        print(f"- {k}: {bool(qc_flags.get(k))}")

    if motion.get("motion_available"):
        print("[QueueFlow] Motion Proxy")
        samples_used = motion.get("samples_used")
        samples_total = motion.get("samples_total")
        if samples_used is not None and samples_total is not None:
            print(f"- samples_used/total: {samples_used}/{samples_total}")
        print(f"- mean_translation_px: {motion.get('mean_translation_px'):.3f}")
        print(f"- mean_translation_norm: {motion.get('mean_translation_norm'):.5f}")
        if motion.get("mean_response") is not None:
            print(f"- mean_response: {motion.get('mean_response'):.3f}")
    else:
        print(f"[QueueFlow] Motion Proxy: unavailable ({motion.get('reason')})")

    print("[QueueFlow] Recommended Settings")
    print(f"- recommended_window_seconds: {recommended['recommended_window_seconds']}")
    print(f"- recommended_forecast_bin_seconds: {recommended['recommended_forecast_bin_seconds']}")
    for note in recommended["notes"]:
        print(f"  - NOTE: {note}")

    print(f"[QueueFlow] Wrote: {out_path}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
