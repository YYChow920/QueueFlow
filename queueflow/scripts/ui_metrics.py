from __future__ import annotations

"""QueueFlow UI-side metric and forecast summarization helpers.

Report linkage:
- Chapter 4.5: queue metrics interpretation for reviewer-facing output
- Chapter 4.6: short-horizon forecast table/chart summarization

Reference linkage used in report:
- [1] Python standard library docs
"""

import csv
import importlib.util
import sys
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parents[1]
CORE_MODULE_PATH = REPO_ROOT / "src." / "1.core.py"
CORE_SPEC = importlib.util.spec_from_file_location("queueflow_numbered_core", CORE_MODULE_PATH)
if CORE_SPEC is None or CORE_SPEC.loader is None:
    raise ImportError(f"Could not load core module from {CORE_MODULE_PATH}")
CORE_MODULE = importlib.util.module_from_spec(CORE_SPEC)
sys.modules[CORE_SPEC.name] = CORE_MODULE
CORE_SPEC.loader.exec_module(CORE_MODULE)
queue_state_badge = CORE_MODULE.queue_state_badge


_OCCUPANCY_ALIASES = ("occupancy", "queue_count", "person_count", "headcount", "track_count", "count", "region_count")
_INFLOW_ALIASES = ("inflow", "in_count", "in_counts", "entry_count", "entries")
_OUTFLOW_ALIASES = ("outflow", "out_count", "out_counts", "exit_count", "exits")
_UNIQUE_PERSONS_ALIASES = ("unique_persons", "unique_count", "distinct_persons")
_OCCUPANCY_LEVELS = [
    (0, 20, "Low", "🟢"),
    (21, 50, "Medium", "🟡"),
    (51, 100, "High", "🟠"),
    (101, 999_999, "Very High", "🔴"),
]
_DEFAULT_STEP_SECONDS = 900
_EMPTY_LEVEL = {"level": "N/A", "range": "—", "emoji": "⚪"}


def _safe_float(value: object, default: float = 0.0) -> float:
    try:
        return float(value)
    except (TypeError, ValueError):
        return default


def _resolve_column(row: dict[str, str], aliases: tuple[str, ...]) -> str:
    for alias in aliases:
        value = row.get(alias, "")
        if value:
            return value
    return ""


def _first_present_alias(row: dict[str, str], aliases: tuple[str, ...]) -> str | None:
    for alias in aliases:
        if row.get(alias, ""):
            return alias
    return None


def _read_step_seconds(forecast_rows: list[dict[str, str]], configured_seconds: int | None) -> tuple[int, str]:
    if configured_seconds:
        return configured_seconds, "config"
    if forecast_rows:
        first = forecast_rows[0]
        for key in ("bin_seconds", "step_seconds"):
            raw = first.get(key, "")
            if raw:
                try:
                    return int(float(raw)), "csv"
                except (TypeError, ValueError):
                    pass
    return _DEFAULT_STEP_SECONDS, "assumed"


def _format_time_to_peak(step_label: str, step_seconds: int) -> str:
    try:
        total_sec = int(float(step_label)) * step_seconds
    except (TypeError, ValueError):
        return f"step {step_label}"

    mins = total_sec // 60
    if mins < 60:
        return f"{mins} min"
    if mins % 60:
        return f"{mins // 60}h {mins % 60}min"
    return f"{mins // 60}h"


def _projection_row(offset_seconds: int, occupancy: float) -> dict[str, str]:
    return {
        "t_offset_min": str(offset_seconds // 60),
        "predicted_occupancy": f"{occupancy:.2f}",
        "state": queue_state_badge(occupancy),
    }



def build_forecast_summary(
    forecast_rows: list[dict[str, str]],
    *,
    step_seconds: int | None = None,
    bin_seconds: int | None = None,
) -> dict[str, str]:
    # Convert raw forecast rows into concise operator-facing signals
    # (peak value, time-to-peak, state badges).
    if not forecast_rows:
        return {
            "peak_occupancy": "N/A",
            "peak_step": "N/A",
            "time_to_peak": "N/A",
            "current_state": "N/A",
            "peak_state": "N/A",
            "num_steps": "0",
            "step_seconds": str(_DEFAULT_STEP_SECONDS),
            "step_seconds_source": "assumed",
        }
    effective_seconds, source = _read_step_seconds(forecast_rows, step_seconds or bin_seconds)

    best_value = -1.0
    best_step = "1"
    first_value = 0.0
    for index, row in enumerate(forecast_rows):
        value = _safe_float(row.get("occupancy_pred", "0"))
        if index == 0:
            first_value = value
        if value > best_value:
            best_value = value
            best_step = row.get("horizon_step", str(index + 1))

    return {
        "peak_occupancy": f"{best_value:.2f}" if best_value >= 0 else "N/A",
        "peak_step": str(best_step),
        "time_to_peak": _format_time_to_peak(best_step, effective_seconds),
        "current_state": queue_state_badge(first_value),
        "peak_state": queue_state_badge(best_value),
        "num_steps": str(len(forecast_rows)),
        "step_seconds": str(effective_seconds),
        "step_seconds_source": source,
    }



def classify_occupancy_level(count: float | int | None) -> dict[str, str]:
    # Human-readable level bins used by UI cards and report screenshots.
    if count is None or (isinstance(count, float) and count != count):
        return dict(_EMPTY_LEVEL)
    rounded = int(round(count))
    for low, high, label, emoji in _OCCUPANCY_LEVELS:
        if low <= rounded <= high:
            return {"level": label, "range": f"{low}+ people" if high >= 999_999 else f"{low}–{high} people", "emoji": emoji}
    return dict(_EMPTY_LEVEL)



def build_observation_summary(headcount_summary: dict[str, object]) -> dict[str, object]:
    return {
        "current": classify_occupancy_level(headcount_summary.get("current_occupancy")),
        "average": classify_occupancy_level(headcount_summary.get("avg_occupancy")),
        "peak": classify_occupancy_level(headcount_summary.get("peak_occupancy")),
    }



def compute_headcount_summary(metrics_csv_path: Path | str | None) -> dict[str, object]:
    # Parse metrics CSV robustly (alias columns included) so UI remains stable
    # across historical schema variants in archived runs.
    result: dict[str, object] = {
        "current_occupancy": None,
        "avg_occupancy": None,
        "peak_occupancy": None,
        "total_inflow": None,
        "total_outflow": None,
        "net_flow": None,
        "total_unique_persons": None,
        "max_unique_per_window": None,
        "frame_count": 0,
        "columns_found": [],
        "columns_expected": list(_OCCUPANCY_ALIASES[:3]) + list(_INFLOW_ALIASES[:2]) + list(_OUTFLOW_ALIASES[:2]) + list(_UNIQUE_PERSONS_ALIASES[:1]),
        "occupancy_column_used": None,
        "csv_path": None,
        "csv_size_bytes": None,
        "observation_summary": build_observation_summary({}),
    }
    if metrics_csv_path is None:
        return result
    path = Path(metrics_csv_path)
    result["csv_path"] = str(path)
    if not path.exists():
        return result
    try:
        result["csv_size_bytes"] = path.stat().st_size
    except OSError:
        pass

    occupancy_values: list[float] = []
    inflow_values: list[float] = []
    outflow_values: list[float] = []
    unique_people_values: list[float] = []
    occupancy_column_used: str | None = None
    try:
        with path.open("r", encoding="utf-8", newline="") as handle:
            reader = csv.DictReader(handle)
            if reader.fieldnames:
                result["columns_found"] = list(reader.fieldnames)
            for row in reader:
                occupancy_raw = _resolve_column(row, _OCCUPANCY_ALIASES)
                if occupancy_raw:
                    if occupancy_column_used is None:
                        occupancy_column_used = _first_present_alias(row, _OCCUPANCY_ALIASES)
                    occupancy_values.append(_safe_float(occupancy_raw))
                for aliases, target in ((_INFLOW_ALIASES, inflow_values), (_OUTFLOW_ALIASES, outflow_values)):
                    raw = _resolve_column(row, aliases)
                    if raw:
                        target.append(_safe_float(raw))
                unique_raw = _resolve_column(row, _UNIQUE_PERSONS_ALIASES)
                if unique_raw:
                    unique_people_values.append(_safe_float(unique_raw))
    except Exception:
        return result

    result["occupancy_column_used"] = occupancy_column_used
    result["frame_count"] = len(occupancy_values)
    if occupancy_values:
        result["current_occupancy"] = round(occupancy_values[-1], 2)
        result["avg_occupancy"] = round(sum(occupancy_values) / len(occupancy_values), 2)
        result["peak_occupancy"] = round(max(occupancy_values), 2)
    if inflow_values:
        result["total_inflow"] = round(sum(inflow_values), 2)
    if outflow_values:
        result["total_outflow"] = round(sum(outflow_values), 2)
    if result["total_inflow"] is not None and result["total_outflow"] is not None:
        result["net_flow"] = round(result["total_inflow"] - result["total_outflow"], 2)
    if unique_people_values:
        max_unique = round(max(unique_people_values), 0)
        result["total_unique_persons"] = max_unique
        result["max_unique_per_window"] = max_unique
    result["observation_summary"] = build_observation_summary(result)
    return result



def generate_forecast_projection(
    headcount_summary: dict[str, object],
    *,
    horizon_steps: int = 3,
    step_seconds: int = 600,
    existing_forecast_rows: list[dict[str, str]] | None = None,
    include_now: bool = False,
) -> tuple[list[dict[str, str]], str]:
    # Prefer model-generated forecast rows; fallback to simple rate projection so
    # the Now/+10/+20/+30 panel can still render in edge cases.
    if existing_forecast_rows and len(existing_forecast_rows) >= 2:
        try:
            resampled = _resample_forecast_to_steps(existing_forecast_rows, horizon_steps=horizon_steps, step_seconds=step_seconds)
            if len(resampled) == horizon_steps:
                current_occ = _safe_float(headcount_summary.get("current_occupancy") or 0)
                if include_now:
                    return ([_projection_row(0, current_occ), *resampled], "ml")
                return resampled, "ml"
        except Exception:
            pass

    current_occ = _safe_float(headcount_summary.get("current_occupancy") or 0)
    total_in = headcount_summary.get("total_inflow")
    total_out = headcount_summary.get("total_outflow")
    frame_count = int(headcount_summary.get("frame_count") or 1)
    if total_in is not None and total_out is not None:
        clip_duration = max(frame_count / 5.0, 1.0)
        in_rate = float(total_in) / clip_duration
        out_rate = float(total_out) / clip_duration
    else:
        in_rate = 0.0
        out_rate = 0.0

    rows: list[dict[str, str]] = []
    occupancy = current_occ
    for index in range(1, horizon_steps + 1):
        occupancy = max(0.0, occupancy + (in_rate - out_rate) * step_seconds)
        rows.append(_projection_row(index * step_seconds, occupancy))
    if include_now:
        return ([_projection_row(0, current_occ), *rows], "projection")
    return rows, "projection"



def _resample_forecast_to_steps(
    forecast_rows: list[dict[str, str]],
    *,
    horizon_steps: int,
    step_seconds: int,
) -> list[dict[str, str]]:
    def interpolate(points: list[tuple[float, float]], target_t: float) -> float:
        if not points:
            return 0.0
        sorted_points = sorted(points, key=lambda item: item[0])
        if target_t <= sorted_points[0][0]:
            return max(0.0, sorted_points[0][1])
        if target_t >= sorted_points[-1][0]:
            return max(0.0, sorted_points[-1][1])
        for index in range(len(sorted_points) - 1):
            t0, v0 = sorted_points[index]
            t1, v1 = sorted_points[index + 1]
            if t0 <= target_t <= t1:
                if t1 == t0:
                    return max(0.0, v0)
                frac = (target_t - t0) / (t1 - t0)
                return max(0.0, v0 + frac * (v1 - v0))
        return max(0.0, sorted_points[-1][1])

    if not forecast_rows:
        return []
    first = forecast_rows[0]
    original_bin = 0.0
    for key in ("bin_seconds", "step_seconds"):
        raw = first.get(key, "")
        if raw:
            try:
                original_bin = float(raw)
                break
            except (TypeError, ValueError):
                pass
    if original_bin <= 0:
        original_bin = _DEFAULT_STEP_SECONDS

    points: list[tuple[float, float]] = []
    for row in forecast_rows:
        try:
            step_index = float(row.get("horizon_step", "0"))
            occupancy = float(row.get("occupancy_pred", "0"))
        except (TypeError, ValueError):
            continue
        points.append((step_index * original_bin, occupancy))
    if not points:
        return []

    result: list[dict[str, str]] = []
    for index in range(1, horizon_steps + 1):
        target_t = index * step_seconds
        interpolated = interpolate(points, target_t)
        result.append(_projection_row(target_t, interpolated))
    return result


__all__ = [
    "build_forecast_summary",
    "build_observation_summary",
    "classify_occupancy_level",
    "compute_headcount_summary",
    "generate_forecast_projection",
    "queue_state_badge",
]
