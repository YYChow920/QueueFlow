from __future__ import annotations

import csv
import re
from dataclasses import dataclass
from pathlib import Path
from typing import Iterable


VIDEO_EXTS = {".mp4", ".mov", ".webm"}


@dataclass(frozen=True)
class HandheldClip:
    clip_id: str
    input_video_path: Path


def try_make_repo_relative(repo_root: Path, path: Path) -> Path:
    """Return a repo-relative path if possible; otherwise keep absolute.

    This avoids crashing when a user points input_dir outside the repo.
    Generated handheld configs are gitignored, but portability is still preferred.
    """

    try:
        return path.resolve().relative_to(repo_root.resolve())
    except Exception:
        return path


def scan_videos(input_dir: Path) -> list[Path]:
    if not input_dir.exists() or not input_dir.is_dir():
        raise FileNotFoundError(f"input_dir not found or not a directory: {input_dir}")

    files: list[Path] = []
    for p in sorted(input_dir.iterdir()):
        if p.is_file() and p.suffix.lower() in VIDEO_EXTS:
            files.append(p)
    return files


def sanitize_clip_id(name: str) -> str:
    s = name.strip().lower()
    s = re.sub(r"[^a-z0-9]+", "_", s)
    s = re.sub(r"_+", "_", s)
    s = s.strip("_")
    return s or "clip"


def make_unique_ids(stems: Iterable[str]) -> list[str]:
    out: list[str] = []
    seen: dict[str, int] = {}
    for stem in stems:
        base = sanitize_clip_id(stem)
        n = seen.get(base, 0)
        if n == 0:
            out.append(base)
        else:
            out.append(f"{base}_{n+1}")
        seen[base] = n + 1
    return out


def try_probe_video_size(video_path: Path) -> tuple[int, int] | None:
    """Best-effort probe; returns (w,h) or None.

    This is intentionally tolerant so tests can use dummy files.
    """

    try:
        import cv2  # local import to keep module import-light

        cap = cv2.VideoCapture(str(video_path))
        try:
            if not cap.isOpened():
                return None
            ok, frame = cap.read()
            if not ok or frame is None:
                return None
            h, w = frame.shape[:2]
            if isinstance(w, int) and isinstance(h, int) and w > 0 and h > 0:
                return (w, h)
            return None
        finally:
            cap.release()
    except Exception:
        return None


def build_full_frame_defaults(w: int, h: int) -> tuple[list[list[int]], list[list[int]], list[list[int]]]:
    roi_polygon = [[0, 0], [max(0, w - 1), 0], [max(0, w - 1), max(0, h - 1)], [0, max(0, h - 1)]]

    y_entry = int(round(h * 0.55))
    y_exit = int(round(h * 0.65))
    entry_line = [[0, y_entry], [max(0, w - 1), y_entry]]
    exit_line = [[0, y_exit], [max(0, w - 1), y_exit]]

    return roi_polygon, entry_line, exit_line


def write_handheld_config_yaml(
    *,
    path: Path,
    input_video_path: Path,
    output_dir: Path,
    roi_polygon: list[list[int]],
    entry_line: list[list[int]],
    exit_line: list[list[int]],
    mode: str,
) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)

    lines: list[str] = []
    lines.append("# Auto-generated (private) handheld config\n")
    lines.append("# NOTE: ROI/lines are FULL_FRAME_DEFAULT placeholders for calibration.\n")
    lines.append("# Next (per clip):\n")
    lines.append("#   python scripts/02_export_first_frame.py --config <this_cfg>\n")
    lines.append("#   python scripts/03_preview_overlay.py --config <this_cfg> --max-seconds 10\n")
    lines.append("#   python scripts/03_inspect_video_qc.py --config <this_cfg>\n")
    lines.append("\n")

    lines.append(f"input_video_path: {input_video_path.as_posix()}\n")
    lines.append(f"output_dir: {output_dir.as_posix()}\n\n")

    lines.append("# Privacy-safe defaults\n")
    lines.append("save_raw_frames: false\n")
    lines.append("save_preview_video: true\n\n")

    # Mobile-friendly defaults
    lines.append("detector_weights_path: yolov8n.pt\n\n")
    lines.append("frame_sample_fps: 5\n")
    lines.append("resize_width: 960\n")
    lines.append("window_seconds: 5\n\n")

    lines.append("# FULL_FRAME_DEFAULT placeholders (auto-generated from first frame when possible)\n")
    lines.append("roi_polygon:\n")
    for x, y in roi_polygon:
        lines.append(f"  - [{x}, {y}]\n")
    lines.append("\n")

    lines.append("entry_line:\n")
    lines.append(f"  - [{entry_line[0][0]}, {entry_line[0][1]}]\n")
    lines.append(f"  - [{entry_line[1][0]}, {entry_line[1][1]}]\n")
    lines.append("exit_line:\n")
    lines.append(f"  - [{exit_line[0][0]}, {exit_line[0][1]}]\n")
    lines.append(f"  - [{exit_line[1][0]}, {exit_line[1][1]}]\n\n")

    lines.append("entry_direction: ANY\n")
    lines.append("exit_direction: ANY\n")
    lines.append("stagnation_speed_threshold_px_s: 10.0\n\n")

    lines.append("forecast_bin_seconds: 30\n")
    lines.append("forecast_horizon_minutes: 120\n")
    lines.append("forecast_mode: projection\n")
    lines.append("projection_step_seconds: 10\n")
    lines.append("rate_estimation_window_seconds: 60\n")
    lines.append("scenario_busy_lambda_multiplier: 1.2\n")
    lines.append("scenario_relief_mu_multiplier: 1.3\n\n")

    lines.append("recommend_occupancy_high_threshold: 30\n")
    lines.append("recommend_net_inflow_threshold: 5\n")
    lines.append("recommend_stagnation_threshold: 0.6\n")
    lines.append("recommend_persistence_steps: 2\n\n")

    # Solutions-only extras are safe to include even in standard mode.
    if mode in {"solutions", "both"}:
        lines.append("# --- Ultralytics Solutions optional settings ---\n")
        lines.append("solutions_classes: [0]\n")
        lines.append("solutions_tracker: botsort.yaml\n")
        lines.append("solutions_conf: 0.25\n")
        lines.append("solutions_iou: 0.7\n")

    path.write_text("".join(lines), encoding="utf-8")


def write_private_manifest_csv(
    *,
    path: Path,
    rows: list[dict[str, str]],
) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8", newline="") as f:
        w = csv.DictWriter(f, fieldnames=["clip_id", "config_path", "mode", "notes"])
        w.writeheader()
        for r in rows:
            w.writerow(r)


def init_handheld_pack(
    *,
    repo_root: Path,
    input_dir: Path,
    pack_id: str,
    mode: str,
) -> tuple[Path, Path, Path]:
    """Initialize pack and return (manifest_path, cfg_dir, out_root)."""

    videos = scan_videos(input_dir)
    if not videos:
        raise ValueError("no video files found")

    clip_ids = make_unique_ids([p.stem for p in videos])

    cfg_dir = (repo_root / "configs" / "handheld_real" / pack_id).resolve()
    out_root = (repo_root / "data" / "processed" / "handheld_real" / pack_id).resolve()
    manifest_path = (repo_root / "docs" / f"handheld_manifest_{pack_id}.csv").resolve()

    rows: list[dict[str, str]] = []
    for clip_id, video_path in zip(clip_ids, videos, strict=True):
        size = try_probe_video_size(video_path)
        if size is None:
            w, h = 640, 360
        else:
            w, h = size

        roi_polygon, entry_line, exit_line = build_full_frame_defaults(w, h)

        cfg_path = (cfg_dir / f"{clip_id}.yaml").resolve()
        output_dir = (out_root / clip_id).resolve()

        write_handheld_config_yaml(
            path=cfg_path,
            input_video_path=try_make_repo_relative(repo_root, video_path),
            output_dir=try_make_repo_relative(repo_root, output_dir),
            roi_polygon=roi_polygon,
            entry_line=entry_line,
            exit_line=exit_line,
            mode=mode,
        )

        rows.append(
            {
                "clip_id": clip_id,
                "config_path": try_make_repo_relative(repo_root, cfg_path).as_posix(),
                "mode": mode,
                "notes": "",
            }
        )

    write_private_manifest_csv(path=manifest_path, rows=rows)
    return manifest_path, cfg_dir, out_root
