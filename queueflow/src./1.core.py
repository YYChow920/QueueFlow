from __future__ import annotations

"""QueueFlow shared core utilities.

Main responsibilities:
- Parse/validate YAML config into a typed QueueFlowConfig object.
- Resolve project-relative paths for runtime and processed artefacts.
- Provide structured JSON logging helpers for reproducible runs.
- Store and format latency profiling payloads for report/demo evidence.
- Provide queue-state badge mapping used by UI and summaries.

Report linkage:
- Chapter 4.2: configuration methodology and validation.
- Chapter 3.6 / 4.4: reproducible artefact flow and runtime observability.
- Chapter 4.5 / 4.6: interpretable queue status labels.
"""

import json
import logging
import math
from dataclasses import dataclass
from datetime import datetime, timezone
from pathlib import Path
from typing import Any
import yaml


@dataclass(frozen=True)
class QueueFlowConfig:
    input_video_path: Path
    output_dir: Path
    roi_polygon: list[tuple[float, float]]
    entry_line: tuple[tuple[float, float], tuple[float, float]]
    exit_line: tuple[tuple[float, float], tuple[float, float]]
    frame_sample_fps: float
    resize_width: int | None
    window_seconds: int
    detector_weights_path: str = "yolov8n.pt"
    stagnation_speed_threshold_px_s: float = 10.0
    entry_direction: str = "ANY"
    exit_direction: str = "ANY"
    save_raw_frames: bool = False
    save_preview_video: bool = True
    forecast_bin_seconds: int = 600
    forecast_horizon_minutes: int = 120
    forecast_mode: str = "projection"
    projection_step_seconds: int = 60
    rate_estimation_window_seconds: int = 300
    scenario_busy_lambda_multiplier: float = 1.2
    scenario_relief_mu_multiplier: float = 1.3
    recommend_occupancy_high_threshold: float = 30.0
    recommend_net_inflow_threshold: float = 5.0
    recommend_stagnation_threshold: float = 0.6
    recommend_persistence_steps: int = 2
    forecast_method: str = "exp_smoothing"
    forecast_ma_window: int = 3
    forecast_exp_alpha: float = 0.3


class ConfigError(ValueError):
    pass


LATENCY_PROFILE_VERSION = 1


@dataclass(frozen=True)
class LatencyBreakdown:
    decode_resize_ms: float
    detect_ms: float
    track_ms: float
    postprocess_ms: float


def _infer_project_root(config_path: Path) -> Path:
    # Supports both configs/*.yaml and configs/runtime_uploads/*.yaml layouts.
    # This keeps path resolution stable when runs are launched from generated
    # runtime configs instead of static template files.
    resolved = config_path.resolve()
    for parent in (resolved.parent, *resolved.parents):
        if parent.name == "configs" and parent.parent.exists():
            return parent.parent
    return resolved.parent


def _read_yaml(path: Path) -> dict[str, Any]:
    if not path.exists():
        raise ConfigError(f"Config file not found: {path}")
    raw = yaml.safe_load(path.read_text(encoding="utf-8"))
    if not isinstance(raw, dict):
        raise ConfigError(f"Config YAML root must be a mapping/object: {path}")
    return raw


def _coerce_path(root: Path, value: Any, field_name: str) -> Path:
    # Config paths can be absolute or project-relative. Relative paths are
    # normalized against inferred project root for consistent runtime behavior.
    if not isinstance(value, str):
        raise ConfigError(f"{field_name} must be a string path")
    path = Path(value).expanduser()
    return path if path.is_absolute() else (root / path).resolve()


def _coerce_number(raw: dict[str, Any], field_name: str, default: float | int | None = None, *, cast=float) -> float | int:
    # Central numeric coercion keeps validation error messages consistent.
    value = raw.get(field_name, default)
    if value is None or isinstance(value, bool):
        raise ConfigError(f"{field_name} must be numeric")
    try:
        return cast(value)
    except Exception as exc:  # noqa: BLE001
        raise ConfigError(f"{field_name} must be numeric") from exc


def _coerce_bool(raw: dict[str, Any], field_name: str, default: bool) -> bool:
    # Accept common string booleans from YAML while still rejecting ambiguous
    # values to avoid silent configuration mistakes.
    value = raw.get(field_name, default)
    if isinstance(value, bool):
        return value
    if isinstance(value, str) and value.strip().lower() in {"true", "1", "yes", "on"}:
        return True
    if isinstance(value, str) and value.strip().lower() in {"false", "0", "no", "off"}:
        return False
    raise ConfigError(f"{field_name} must be boolean")


def _coerce_points(raw: dict[str, Any], field_name: str, *, exact: int | None = None, minimum: int = 0) -> list[tuple[float, float]]:
    # Used for ROI polygon and entry/exit line geometry validation.
    value = raw.get(field_name)
    if not isinstance(value, list):
        raise ConfigError(f"{field_name} must be a list of [x, y] points")
    points = []
    for point in value:
        if not isinstance(point, (list, tuple)) or len(point) != 2:
            raise ConfigError(f"{field_name} has invalid points")
        points.append((float(point[0]), float(point[1])))
    if (exact is not None and len(points) != exact) or len(points) < minimum:
        raise ConfigError(f"{field_name} has invalid points")
    return points


def load_config(path: str | Path) -> QueueFlowConfig:
    # Core configuration entry point for launcher/UI/pipeline.
    # Converts raw YAML into a strongly typed dataclass used across modules.
    config_path = Path(path).expanduser()
    raw = _read_yaml(config_path)
    root = _infer_project_root(config_path)
    required = ["input_video_path", "output_dir", "roi_polygon", "entry_line", "exit_line", "frame_sample_fps", "window_seconds"]
    missing = [name for name in required if name not in raw]
    if missing:
        raise ConfigError(f"Missing keys in {config_path}: {', '.join(missing)}")

    resize_width = raw.get("resize_width")
    resize_width = None if resize_width in {None, ""} else int(_coerce_number(raw, "resize_width", cast=int))
    return QueueFlowConfig(
        input_video_path=_coerce_path(root, raw.get("input_video_path"), "input_video_path"),
        output_dir=_coerce_path(root, raw.get("output_dir"), "output_dir"),
        roi_polygon=_coerce_points(raw, "roi_polygon", minimum=3),
        entry_line=tuple(_coerce_points(raw, "entry_line", exact=2)),
        exit_line=tuple(_coerce_points(raw, "exit_line", exact=2)),
        frame_sample_fps=float(_coerce_number(raw, "frame_sample_fps")),
        resize_width=resize_width,
        window_seconds=int(_coerce_number(raw, "window_seconds", cast=int)),
        detector_weights_path=str(raw.get("detector_weights_path", "yolov8n.pt")).strip() or "yolov8n.pt",
        stagnation_speed_threshold_px_s=float(_coerce_number(raw, "stagnation_speed_threshold_px_s", 10.0)),
        entry_direction=str(raw.get("entry_direction", "ANY")).upper(),
        exit_direction=str(raw.get("exit_direction", "ANY")).upper(),
        save_raw_frames=_coerce_bool(raw, "save_raw_frames", False),
        save_preview_video=_coerce_bool(raw, "save_preview_video", True),
        forecast_bin_seconds=int(_coerce_number(raw, "forecast_bin_seconds", 600, cast=int)),
        forecast_horizon_minutes=int(_coerce_number(raw, "forecast_horizon_minutes", 120, cast=int)),
        forecast_mode=str(raw.get("forecast_mode", "projection")).lower(),
        projection_step_seconds=int(_coerce_number(raw, "projection_step_seconds", 60, cast=int)),
        rate_estimation_window_seconds=int(_coerce_number(raw, "rate_estimation_window_seconds", 300, cast=int)),
        scenario_busy_lambda_multiplier=float(_coerce_number(raw, "scenario_busy_lambda_multiplier", 1.2)),
        scenario_relief_mu_multiplier=float(_coerce_number(raw, "scenario_relief_mu_multiplier", 1.3)),
        recommend_occupancy_high_threshold=float(_coerce_number(raw, "recommend_occupancy_high_threshold", 30.0)),
        recommend_net_inflow_threshold=float(_coerce_number(raw, "recommend_net_inflow_threshold", 5.0)),
        recommend_stagnation_threshold=float(_coerce_number(raw, "recommend_stagnation_threshold", 0.6)),
        recommend_persistence_steps=int(_coerce_number(raw, "recommend_persistence_steps", 2, cast=int)),
        forecast_method=str(raw.get("forecast_method", "exp_smoothing")),
        forecast_ma_window=int(_coerce_number(raw, "forecast_ma_window", 3, cast=int)),
        forecast_exp_alpha=float(_coerce_number(raw, "forecast_exp_alpha", 0.3)),
    )


def setup_logging(level: int = logging.INFO) -> None:
    logging.basicConfig(level=level, format="%(message)s")


def log_event(level: int, event: str, **fields: Any) -> None:
    # JSON log events make workflow traces easy to parse and archive.
    payload = {"ts": datetime.now(timezone.utc).isoformat(), "level": logging.getLevelName(level), "event": event, **fields}
    logging.log(level, json.dumps(payload, ensure_ascii=False))


def info(event: str, **fields: Any) -> None:
    log_event(logging.INFO, event, **fields)


def warn(event: str, **fields: Any) -> None:
    log_event(logging.WARNING, event, **fields)


def error(event: str, **fields: Any) -> None:
    log_event(logging.ERROR, event, **fields)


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
    # Convert accumulated stage timings to per-frame latency terms so runs with
    # different clip lengths can still be compared fairly.
    scale = (1.0 / processed_frames) if processed_frames else 0.0

    return {
        "version": LATENCY_PROFILE_VERSION,
        "created_at": datetime.now(timezone.utc).isoformat(),
        "config_path": str(config_path),
        "input_video_path": str(input_video_path),
        "processed_frames": int(processed_frames),
        "elapsed_s": float(elapsed_s),
        "effective_fps": float(effective_fps),
        "breakdown_ms_per_frame": {
            "decode_resize": float(breakdown.decode_resize_ms * scale),
            "detect": float(breakdown.detect_ms * scale),
            "track": float(breakdown.track_ms * scale),
            "postprocess": float(breakdown.postprocess_ms * scale),
        },
        "notes": notes or "",
    }


def try_read_latency_profile(path: Path) -> dict[str, Any] | None:
    # Optional helper: return None when profile does not exist.
    return json.loads(path.read_text(encoding="utf-8")) if path.exists() else None


def format_latency_one_liner(payload: dict[str, Any]) -> str:
    # Report-friendly compact summary line for markdown outputs.
    per_frame = payload.get("breakdown_ms_per_frame") or {}
    if not isinstance(per_frame, dict):
        per_frame = {}

    def value(*keys: str) -> str:
        for key in keys:
            current = per_frame.get(key)
            if isinstance(current, (int, float)):
                return f"{float(current):.2f}"
        return "N/A"

    fps = payload.get("effective_fps")
    fps_text = f"{float(fps):.2f}" if isinstance(fps, (int, float)) else "N/A"
    frames = payload.get("processed_frames", "N/A")
    return f"- latency: fps={fps_text}, frames={frames}, ms/frame decode={value('decode_resize', 'decode_resize_ms')} detect={value('detect', 'detect_ms')} track={value('track', 'track_ms')} post={value('postprocess', 'postprocess_ms')}"


def queue_state_badge(occupancy: float) -> str:
    # Interpretable occupancy buckets used in UI/status summaries.
    if not math.isfinite(occupancy):
        return "N/A"
    if occupancy < 5:
        return "Low"
    if occupancy < 15:
        return "Moderate"
    if occupancy < 30:
        return "High"
    return "Critical"