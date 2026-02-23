from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Any, Iterable, Mapping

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
    # Privacy / safety defaults
    save_raw_frames: bool = False
    save_preview_video: bool = True
    # Phase 4: forecasting defaults (baselines)
    forecast_bin_seconds: int = 600
    forecast_horizon_minutes: int = 120
    forecast_method: str = "exp_smoothing"
    forecast_ma_window: int = 3
    forecast_exp_alpha: float = 0.3
    # Projection-based forecasting (mobile/low-data)
    forecast_mode: str = "baseline"  # baseline|projection
    projection_step_seconds: int = 60
    rate_estimation_window_seconds: int = 300
    scenario_busy_lambda_multiplier: float = 1.2
    scenario_relief_mu_multiplier: float = 1.3
    # Phase 6: recommendation thresholds
    recommend_occupancy_high_threshold: float = 30.0
    recommend_net_inflow_threshold: float = 5.0
    recommend_stagnation_threshold: float = 0.6
    recommend_persistence_steps: int = 2


class ConfigError(ValueError):
    pass


def load_config(path: str | Path) -> QueueFlowConfig:
    config_path = Path(path).expanduser()
    if not config_path.exists():
        raise ConfigError(f"Config file not found: {config_path}")

    try:
        raw = yaml.safe_load(config_path.read_text(encoding="utf-8"))
    except Exception as e:  # noqa: BLE001
        raise ConfigError(f"Failed to read YAML config: {config_path} ({e})") from e

    if not isinstance(raw, dict):
        raise ConfigError(f"Config YAML root must be a mapping/object: {config_path}")

    project_root = _infer_project_root(config_path)
    data = raw  # type: ignore[assignment]

    _require_keys(
        data,
        [
            "input_video_path",
            "output_dir",
            "roi_polygon",
            "entry_line",
            "exit_line",
            "frame_sample_fps",
            "window_seconds",
        ],
        where=str(config_path),
    )

    input_video_path = _as_path(data["input_video_path"], key="input_video_path", base_dir=project_root)
    output_dir = _as_path(data["output_dir"], key="output_dir", base_dir=project_root)
    detector_weights_path = str(data.get("detector_weights_path", "yolov8n.pt"))
    if detector_weights_path.strip() == "":
        detector_weights_path = "yolov8n.pt"
    roi_polygon = _as_polygon(data["roi_polygon"], key="roi_polygon")
    entry_line = _as_line(data["entry_line"], key="entry_line")
    exit_line = _as_line(data["exit_line"], key="exit_line")
    frame_sample_fps = _as_float(data["frame_sample_fps"], key="frame_sample_fps")
    if frame_sample_fps <= 0:
        raise ConfigError("frame_sample_fps must be > 0")
    window_seconds = _as_int(data["window_seconds"], key="window_seconds")
    if window_seconds <= 0:
        raise ConfigError("window_seconds must be > 0")

    resize_width = None
    if "resize_width" in data and data["resize_width"] is not None:
        resize_width = _as_int(data["resize_width"], key="resize_width")
        if resize_width <= 0:
            raise ConfigError("resize_width must be > 0")

    stagnation_speed_threshold_px_s = float(data.get("stagnation_speed_threshold_px_s", 10.0))
    if stagnation_speed_threshold_px_s < 0:
        raise ConfigError("stagnation_speed_threshold_px_s must be >= 0")

    entry_direction = str(data.get("entry_direction", "ANY")).upper()
    exit_direction = str(data.get("exit_direction", "ANY")).upper()
    _validate_direction(entry_direction, where="entry_direction")
    _validate_direction(exit_direction, where="exit_direction")

    save_raw_frames = _as_bool(data.get("save_raw_frames", False), key="save_raw_frames")
    save_preview_video = _as_bool(data.get("save_preview_video", True), key="save_preview_video")

    forecast_bin_seconds = _as_int(data.get("forecast_bin_seconds", 600), key="forecast_bin_seconds")
    if forecast_bin_seconds <= 0:
        raise ConfigError("forecast_bin_seconds must be > 0")

    forecast_horizon_minutes = _as_int(
        data.get("forecast_horizon_minutes", 120), key="forecast_horizon_minutes"
    )
    if forecast_horizon_minutes <= 0:
        raise ConfigError("forecast_horizon_minutes must be > 0")

    forecast_method = str(data.get("forecast_method", "exp_smoothing"))

    forecast_ma_window = _as_int(data.get("forecast_ma_window", 3), key="forecast_ma_window")
    if forecast_ma_window <= 0:
        raise ConfigError("forecast_ma_window must be > 0")

    forecast_exp_alpha = _as_float(data.get("forecast_exp_alpha", 0.3), key="forecast_exp_alpha")
    if not (0.0 < forecast_exp_alpha <= 1.0):
        raise ConfigError("forecast_exp_alpha must be in (0, 1]")

    forecast_mode = str(data.get("forecast_mode", "baseline")).lower()
    if forecast_mode not in {"baseline", "projection"}:
        raise ConfigError("forecast_mode must be one of: baseline, projection")

    projection_step_seconds = _as_int(data.get("projection_step_seconds", 60), key="projection_step_seconds")
    if projection_step_seconds <= 0:
        raise ConfigError("projection_step_seconds must be > 0")

    rate_estimation_window_seconds = _as_int(
        data.get("rate_estimation_window_seconds", 300), key="rate_estimation_window_seconds"
    )
    if rate_estimation_window_seconds <= 0:
        raise ConfigError("rate_estimation_window_seconds must be > 0")

    scenario_busy_lambda_multiplier = _as_float(
        data.get("scenario_busy_lambda_multiplier", 1.2), key="scenario_busy_lambda_multiplier"
    )
    if scenario_busy_lambda_multiplier <= 0:
        raise ConfigError("scenario_busy_lambda_multiplier must be > 0")

    scenario_relief_mu_multiplier = _as_float(
        data.get("scenario_relief_mu_multiplier", 1.3), key="scenario_relief_mu_multiplier"
    )
    if scenario_relief_mu_multiplier <= 0:
        raise ConfigError("scenario_relief_mu_multiplier must be > 0")

    recommend_occupancy_high_threshold = _as_float(
        data.get("recommend_occupancy_high_threshold", 30.0), key="recommend_occupancy_high_threshold"
    )
    recommend_net_inflow_threshold = _as_float(
        data.get("recommend_net_inflow_threshold", 5.0), key="recommend_net_inflow_threshold"
    )
    recommend_stagnation_threshold = _as_float(
        data.get("recommend_stagnation_threshold", 0.6), key="recommend_stagnation_threshold"
    )
    recommend_persistence_steps = _as_int(
        data.get("recommend_persistence_steps", 2), key="recommend_persistence_steps"
    )
    if recommend_persistence_steps <= 0:
        raise ConfigError("recommend_persistence_steps must be > 0")

    return QueueFlowConfig(
        input_video_path=input_video_path,
        output_dir=output_dir,
        detector_weights_path=detector_weights_path,
        roi_polygon=roi_polygon,
        entry_line=entry_line,
        exit_line=exit_line,
        frame_sample_fps=frame_sample_fps,
        resize_width=resize_width,
        window_seconds=window_seconds,
        stagnation_speed_threshold_px_s=stagnation_speed_threshold_px_s,
        entry_direction=entry_direction,
        exit_direction=exit_direction,
        save_raw_frames=save_raw_frames,
        save_preview_video=save_preview_video,
        forecast_bin_seconds=forecast_bin_seconds,
        forecast_horizon_minutes=forecast_horizon_minutes,
        forecast_method=forecast_method,
        forecast_ma_window=forecast_ma_window,
        forecast_exp_alpha=forecast_exp_alpha,
        forecast_mode=forecast_mode,
        projection_step_seconds=projection_step_seconds,
        rate_estimation_window_seconds=rate_estimation_window_seconds,
        scenario_busy_lambda_multiplier=scenario_busy_lambda_multiplier,
        scenario_relief_mu_multiplier=scenario_relief_mu_multiplier,
        recommend_occupancy_high_threshold=recommend_occupancy_high_threshold,
        recommend_net_inflow_threshold=recommend_net_inflow_threshold,
        recommend_stagnation_threshold=recommend_stagnation_threshold,
        recommend_persistence_steps=recommend_persistence_steps,
    )


def _require_keys(data: dict[str, Any], keys: Iterable[str], *, where: str) -> None:
    missing = [k for k in keys if k not in data]
    if missing:
        raise ConfigError(f"Missing keys in {where}: {', '.join(missing)}")


def _infer_project_root(config_path: Path) -> Path:
    # Expect config at <project_root>/configs/*.yaml, but fall back to its parent.
    parent = config_path.resolve().parent
    if parent.name == "configs" and parent.parent.exists():
        return parent.parent
    return parent


def _as_mapping(value: Any, *, key: str) -> Mapping[str, Any]:
    if not isinstance(value, dict):
        raise ConfigError(f"{key} must be a mapping/object")
    return value


def _as_path(value: Any, *, key: str, base_dir: Path) -> Path:
    if not isinstance(value, str):
        raise ConfigError(f"{key} must be a string path")
    p = Path(value).expanduser()
    if not p.is_absolute():
        p = (base_dir / p).resolve()
    return p


def _as_float(value: Any, *, key: str) -> float:
    if isinstance(value, (int, float)):
        return float(value)
    if isinstance(value, str):
        try:
            return float(value)
        except ValueError as e:
            raise ConfigError(f"{key} must be a number") from e
    raise ConfigError(f"{key} must be a number")


def _as_int(value: Any, *, key: str) -> int:
    if isinstance(value, bool):
        raise ConfigError(f"{key} must be an integer")
    if isinstance(value, int):
        return value
    if isinstance(value, float) and float(int(value)) == float(value):
        return int(value)
    if isinstance(value, str):
        try:
            return int(value)
        except ValueError as e:
            raise ConfigError(f"{key} must be an integer") from e
    raise ConfigError(f"{key} must be an integer")


def _as_point(value: Any, *, key: str) -> tuple[float, float]:
    if (
        isinstance(value, (list, tuple))
        and len(value) == 2
        and isinstance(value[0], (int, float))
        and isinstance(value[1], (int, float))
    ):
        return (float(value[0]), float(value[1]))
    raise ConfigError(f"{key} must be a pair like [x, y]")


def _as_bool(value: Any, *, key: str) -> bool:
    if isinstance(value, bool):
        return value
    if isinstance(value, int) and value in (0, 1):
        return bool(value)
    if isinstance(value, str):
        v = value.strip().lower()
        if v in {"true", "1", "yes", "y", "on"}:
            return True
        if v in {"false", "0", "no", "n", "off"}:
            return False
    raise ConfigError(f"{key} must be a boolean")


def _as_polygon(value: Any, *, key: str) -> list[tuple[float, float]]:
    if not isinstance(value, list):
        raise ConfigError(f"{key} must be a list of [x,y] points")
    points = [_as_point(p, key=f"{key}[{i}]") for i, p in enumerate(value)]
    if len(points) < 3:
        raise ConfigError(f"{key} must have at least 3 points")
    return points


def _as_line(value: Any, *, key: str) -> tuple[tuple[float, float], tuple[float, float]]:
    if not isinstance(value, list) or len(value) != 2:
        raise ConfigError(f"{key} must be a list with 2 points: [[x1,y1],[x2,y2]]")
    p1 = _as_point(value[0], key=f"{key}[0]")
    p2 = _as_point(value[1], key=f"{key}[1]")
    if p1 == p2:
        raise ConfigError(f"{key} points must not be identical")
    return (p1, p2)


def _validate_direction(value: str, *, where: str) -> None:
    allowed = {"ANY", "NEG_TO_POS", "POS_TO_NEG"}
    if value not in allowed:
        raise ConfigError(f"{where} must be one of: {', '.join(sorted(allowed))}")
