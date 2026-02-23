from __future__ import annotations

import json
from dataclasses import dataclass
from datetime import datetime, timezone
from pathlib import Path
from typing import Any


LATENCY_PROFILE_VERSION = 1


@dataclass(frozen=True)
class LatencyBreakdown:
    decode_resize_ms: float
    detect_ms: float
    track_ms: float
    postprocess_ms: float


def build_latency_profile_payload(
    *,
    config_path: Path,
    input_video_path: Path,
    processed_frames: int,
    elapsed_s: float,
    effective_fps: float,
    breakdown: LatencyBreakdown,
    notes: str | None = None,
) -> dict[str, Any]:
    now = datetime.now(timezone.utc).isoformat()
    return {
        "version": LATENCY_PROFILE_VERSION,
        "created_at": now,
        "config_path": str(config_path),
        "input_video_path": str(input_video_path),
        "processed_frames": int(processed_frames),
        "elapsed_s": float(elapsed_s),
        "effective_fps": float(effective_fps),
        "breakdown_ms_total": {
            "decode_resize": float(breakdown.decode_resize_ms),
            "detect": float(breakdown.detect_ms),
            "track": float(breakdown.track_ms),
            "postprocess": float(breakdown.postprocess_ms),
        },
        "breakdown_ms_per_frame": {
            "decode_resize": float(breakdown.decode_resize_ms / processed_frames) if processed_frames else 0.0,
            "detect": float(breakdown.detect_ms / processed_frames) if processed_frames else 0.0,
            "track": float(breakdown.track_ms / processed_frames) if processed_frames else 0.0,
            "postprocess": float(breakdown.postprocess_ms / processed_frames) if processed_frames else 0.0,
        },
        "notes": notes or "",
    }


def try_read_latency_profile(path: Path) -> dict[str, Any] | None:
    if not path.exists():
        return None
    payload = json.loads(path.read_text(encoding="utf-8"))
    if not isinstance(payload, dict):
        raise ValueError("latency profile is not a JSON object")
    return payload


def format_latency_one_liner(payload: dict[str, Any]) -> str:
    fps = payload.get("effective_fps")
    frames = payload.get("processed_frames")
    per_frame = payload.get("breakdown_ms_per_frame")

    def _f(v: object) -> str:
        if isinstance(v, (int, float)):
            return f"{float(v):.2f}"
        return "N/A"

    decode_pf = detect_pf = track_pf = post_pf = "N/A"
    if isinstance(per_frame, dict):
        decode_pf = _f(per_frame.get("decode_resize"))
        detect_pf = _f(per_frame.get("detect"))
        track_pf = _f(per_frame.get("track"))
        post_pf = _f(per_frame.get("postprocess"))

    return (
        f"- latency: fps={_f(fps)}, frames={frames if isinstance(frames, int) else 'N/A'}, "
        f"ms/frame decode={decode_pf} detect={detect_pf} track={track_pf} post={post_pf}"
    )
