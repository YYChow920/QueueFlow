from __future__ import annotations

"""QueueFlow workflow helpers for UI-to-backend handoff.

Report linkage:
- Chapter 3.6: data flow and artefact flow
- Chapter 4.2: runtime YAML generation from template config
- Chapter 4.3: upload-first workflow support

Reference linkage used in report:
- [1] Python standard library docs
- [7] YAML specification
"""

import csv
import re
import uuid
import zipfile
from dataclasses import dataclass
from datetime import datetime
from functools import partial
from pathlib import Path

import yaml


@dataclass(frozen=True)
class PreviewVideoResult:
    path: Path | None
    reason: str
    mime: str
    filename: str


@dataclass(frozen=True)
class DiscoveredArtefact:
    path: Path | None
    reason: str


_UPLOAD_SIZE_LIMIT_BYTES = 200 * 1024 * 1024
_VIDEO_PREVIEW_MIME_MAP: dict[str, str] = {
    ".mp4": "video/mp4",
    ".mov": "video/quicktime",
    ".webm": "video/webm",
    ".avi": "video/x-msvideo",
}
_PREVIEW_EXTENSIONS = (".mp4", ".mov", ".webm", ".avi")
_ZIP_INCLUDE_PATTERNS = [
    "metrics_*.csv",
    "forecast_*.csv",
    "report_*.md",
    "recommendations_*.json",
    "preview_*.mp4",
    "preview_*.webm",
    "preview_*.avi",
    "*.png",
    "*.pdf",
    "qc/*.json",
]
_STEP_COMMANDS: dict[str, tuple[str, str]] = {
    "sanity": ("review", "sanity"),
    "qc": ("review", "qc"),
    "preview": ("review", "preview"),
}


def build_command(
    *,
    step_key: str,
    python_executable: str,
    repo_root: Path,
    config_path: Path | None,
    preview_seconds: int = 10,
) -> list[str]:
    # Central command factory keeps UI execution path deterministic:
    # review(sanity/qc/preview) and run_all pipeline entry.
    key = step_key.strip().lower()
    if config_path is None:
        raise ValueError(f"config_path is required for step: {key}")
    numbered_app_core = repo_root / "src." / "2.app_core.py"
    legacy_app_core = repo_root / "src" / "app_core.py"

    app_core_entry = numbered_app_core if numbered_app_core.exists() else legacy_app_core
    run_pipeline_candidates = (
        repo_root / "scripts" / "run_pipeline.py",
    )
    if key in _STEP_COMMANDS:
        command_group, command_name = _STEP_COMMANDS[key]
        if app_core_entry.exists():
            command = [
                python_executable,
                str(app_core_entry),
                command_group,
                command_name,
                "--config",
                str(config_path),
            ]
        else:
            command = [python_executable, "-m", "app_core", command_group, command_name, "--config", str(config_path)]
        if key == "preview":
            command.extend(["--max-seconds", str(preview_seconds)])
        return command
    if key == "run_all":
        run_pipeline_entry = next((path for path in run_pipeline_candidates if path.exists()), None)
        if run_pipeline_entry is None:
            expected = " or ".join(str(path) for path in run_pipeline_candidates)
            raise FileNotFoundError(f"run_pipeline entry script not found. Expected one of: {expected}")
        return [python_executable, str(run_pipeline_entry), "--config", str(config_path)]
    raise ValueError(f"Unknown step_key: {step_key}")


def final_demo_run_readiness(uploaded_video_path: Path | str | None, active_config_path: Path | str | None) -> tuple[bool, str]:
    # Guard rails for the report's "upload -> runtime config -> run" sequence.
    if not uploaded_video_path:
        return False, "Upload a video first."
    upload_path = Path(uploaded_video_path)
    if not upload_path.exists():
        return False, "Uploaded video could not be found. Please upload again."
    if not active_config_path:
        return False, "Preparing your video for analysis. Please wait a moment."
    runtime_path = Path(active_config_path)
    if not runtime_path.exists():
        return False, "Video setup is incomplete. Please upload again."
    return True, "Ready to run."


def resolve_final_demo_run_config(template_config: Path, active_config_path: Path | None) -> Path:
    # Enforce runtime-generated YAML usage; template config is baseline only.
    if active_config_path is None or not active_config_path.exists():
        raise FileNotFoundError("Video setup is not ready. Please upload a video again.")
    template_resolved = template_config.resolve()
    active_resolved = active_config_path.resolve()
    if active_resolved == template_resolved:
        raise ValueError("Final demo run must use a generated runtime config, not the template config.")
    return active_resolved


def persist_uploaded_video(repo_root: Path, *, filename: str, content: bytes) -> tuple[Path, dict[str, object]]:
    # Save uploads under day/uuid layout to avoid collisions and improve traceability.
    safe_name = re.sub(r"[^A-Za-z0-9._-]", "_", filename.strip()) or "uploaded_video.mp4"
    ext = Path(safe_name).suffix.lower() or ".mp4"
    day_str = datetime.now().strftime("%Y%m%d")
    uid = str(uuid.uuid4())
    upload_dir = repo_root / "data" / "raw_videos" / "runtime_uploads" / day_str / uid
    upload_dir.mkdir(parents=True, exist_ok=True)
    out_path = (upload_dir / safe_name).resolve()
    out_path.write_bytes(content)
    return out_path, {"name": filename, "size_bytes": len(content), "ext": ext}


upload_size_guard = lambda size_bytes, limit_bytes=_UPLOAD_SIZE_LIMIT_BYTES: (  # noqa: E731
    (True, "")
    if size_bytes <= limit_bytes
    else (
        False,
        f"File is too large ({size_bytes / (1024 * 1024):.1f} MB). Upload limit is {limit_bytes / (1024 * 1024):.0f} MB. "
        "Use a shorter clip (2–5 min recommended). Local file path uploads are recommended for larger videos.",
    )
)


def create_runtime_config_from_template(
    repo_root: Path,
    *,
    template_config: Path,
    uploaded_video_path: Path,
    run_id: str | None = None,
    save_preview_video: bool = True,
) -> Path:
    # Main Chapter 4.2 mechanism: clone template YAML, inject run-specific paths,
    # and pin short-horizon forecast defaults used in the final demo flow.
    raw = yaml.safe_load(template_config.read_text(encoding="utf-8")) or {}
    if not isinstance(raw, dict):
        raise ValueError(f"Template config must be a YAML mapping: {template_config}")
    resolved_video = uploaded_video_path.resolve()
    effective_run_id = (run_id or datetime.now().strftime("%Y%m%d_%H%M%S")).strip()
    safe_name = re.sub(r"[^A-Za-z0-9._-]", "_", uploaded_video_path.name.strip()) or "uploaded_video.mp4"
    safe_stem = Path(safe_name).stem or "uploaded_video"
    generated = dict(raw)
    generated["video_id"] = safe_stem
    generated["input_video_path"] = str(resolved_video)
    generated["output_dir"] = f"data/processed/on_location_{effective_run_id}"
    generated["save_preview_video"] = bool(save_preview_video)
    generated["forecast_bin_seconds"] = 600
    generated.setdefault("forecast_horizon_seconds", 1800)
    out_dir = repo_root / "configs" / "runtime_uploads"
    out_dir.mkdir(parents=True, exist_ok=True)
    out_path = out_dir / f"on_location_{effective_run_id}.yaml"
    out_path.write_text(yaml.safe_dump(generated, sort_keys=False), encoding="utf-8")
    return out_path


def summarize_outcomes(config_path: Path) -> dict[str, str]:
    # Lightweight artefact summary for UI cards after pipeline completion.
    try:
        raw = yaml.safe_load(config_path.read_text(encoding="utf-8")) or {}
    except Exception:
        raw = {}
    out_dir_text = str(raw.get("output_dir", ""))
    if not out_dir_text:
        return {
            "headcount_now": "N/A",
            "forecast_next": "N/A",
            "forecast_busy": "N/A",
            "forecast_relief": "N/A",
            "metrics_csv": "N/A",
            "forecast_csv": "N/A",
            "report_md": "N/A",
        }

    parent = config_path.parent
    if parent.name == "configs" and parent.parent.exists():
        project_root = parent.parent
    elif parent.name == "runtime_uploads" and parent.parent.name == "configs" and parent.parent.parent.exists():
        project_root = parent.parent.parent
    else:
        project_root = config_path.parents[1] if len(config_path.parents) > 1 else parent

    out_dir = Path(out_dir_text)
    if not out_dir.is_absolute():
        out_dir = (project_root / out_dir).resolve()
    if out_dir.exists():
        metrics = sorted(
            (path for path in out_dir.glob("metrics_*.csv") if path.is_file()),
            key=lambda path: path.stat().st_mtime,
            reverse=True,
        )
        forecasts = sorted(
            (path for path in out_dir.glob("forecast_*.csv") if path.is_file()),
            key=lambda path: path.stat().st_mtime,
            reverse=True,
        )
        reports = sorted(
            (path for path in out_dir.glob("report_*.md") if path.is_file()),
            key=lambda path: path.stat().st_mtime,
            reverse=True,
        )
        previews = sorted(
            (path for path in out_dir.glob("preview_*.mp4") if path.is_file()),
            key=lambda path: path.stat().st_mtime,
            reverse=True,
        )
    else:
        metrics = forecasts = reports = previews = []

    metrics_csv = metrics[0] if metrics else None
    forecast_csv = forecasts[0] if forecasts else None
    report_md = reports[0] if reports else None
    preview_mp4 = previews[0] if previews else None

    headcount_now = "N/A"
    if metrics_csv is not None:
        with metrics_csv.open("r", encoding="utf-8", newline="") as handle:
            reader = csv.DictReader(handle)
            last = None
            for row in reader:
                last = row
        if last is not None and "occupancy" in last:
            value = last.get("occupancy")
            try:
                headcount_now = f"{float(value):.2f}" if value not in (None, "") else "N/A"
            except Exception:
                headcount_now = "N/A"

    forecast_next = forecast_busy = forecast_relief = "N/A"
    if forecast_csv is not None:
        with forecast_csv.open("r", encoding="utf-8", newline="") as handle:
            first = next(csv.DictReader(handle), None)
        if first is not None:
            for field, key in (
                ("occupancy_pred", "forecast_next"),
                ("occupancy_pred_busy", "forecast_busy"),
                ("occupancy_pred_relief", "forecast_relief"),
            ):
                raw_value = first.get(field)
                try:
                    value = f"{float(raw_value):.2f}" if raw_value not in (None, "") else "N/A"
                except Exception:
                    value = "N/A"
                if key == "forecast_next":
                    forecast_next = value
                elif key == "forecast_busy":
                    forecast_busy = value
                else:
                    forecast_relief = value

    return {
        "headcount_now": headcount_now,
        "forecast_next": forecast_next,
        "forecast_busy": forecast_busy,
        "forecast_relief": forecast_relief,
        "metrics_csv": str(metrics_csv) if metrics_csv is not None else "N/A",
        "forecast_csv": str(forecast_csv) if forecast_csv is not None else "N/A",
        "report_md": str(report_md) if report_md is not None else "N/A",
        "preview_mp4": str(preview_mp4) if preview_mp4 is not None else "N/A",
    }


def discover_preview_video(output_dir: Path, *, prefer_solutions: bool = False) -> PreviewVideoResult:
    output_dir = output_dir.resolve()
    if not output_dir.exists():
        return PreviewVideoResult(path=None, reason=f"Output directory does not exist: {output_dir}", mime="", filename="")

    candidates: list[Path] = []
    for ext in _PREVIEW_EXTENSIONS:
        candidates.extend(path for path in output_dir.glob(f"preview_*{ext}") if path.is_file())

    if not candidates:
        return PreviewVideoResult(path=None, reason="Preview not generated. Check save_preview_video flag in config or rerun the preview step from the local UI", mime="", filename="")

    if prefer_solutions:
        solutions = [path for path in candidates if "solutions" in path.name.lower()]
        if solutions:
            candidates = solutions

    best = max(candidates, key=lambda path: path.stat().st_mtime).resolve()
    mime = detect_video_mime(best)
    return PreviewVideoResult(path=best, reason="", mime=mime, filename=best.name)


def discover_output_file(
    output_dir: Path | str,
    *,
    pattern: str,
    missing_reason: str,
    prefer_solutions: bool = False,
) -> DiscoveredArtefact:
    output_dir_obj = Path(output_dir).resolve()
    if not output_dir_obj.exists():
        return DiscoveredArtefact(path=None, reason=f"Output directory does not exist: {output_dir_obj}")

    candidates = sorted(
        (path for path in output_dir_obj.glob(pattern) if path.is_file()),
        key=lambda path: path.stat().st_mtime,
        reverse=True,
    )
    if not candidates:
        return DiscoveredArtefact(path=None, reason=missing_reason)

    if prefer_solutions:
        solutions = [path for path in candidates if "solutions" in path.name.lower()]
        if solutions:
            return DiscoveredArtefact(path=solutions[0], reason="")
    return DiscoveredArtefact(path=candidates[0], reason="")


discover_metrics_csv = partial(
    discover_output_file,
    pattern="metrics_*.csv",
    missing_reason="No metrics_*.csv found in output directory. Pipeline may not have completed.",
    prefer_solutions=True,
)
discover_forecast_csv = partial(
    discover_output_file,
    pattern="forecast_*.csv",
    missing_reason="No forecast_*.csv found. Short clips use rate-based projection instead.",
)
discover_report = partial(
    discover_output_file,
    pattern="report_*.md",
    missing_reason="No report_*.md found.",
)


def build_last_run_payload(
    *,
    output_dir: str,
    preview_path: str,
    preview_mime: str,
    outputs_manifest: list[dict[str, str]],
    headcount_now: str,
    forecast_next: str,
    forecast_busy: str,
    forecast_relief: str,
    metrics_csv: str,
    forecast_csv: str,
    report_md: str,
    preview_mp4: str,
    config_path: str,
    run_id: str,
    forecast_rows: list[dict[str, str]] | None = None,
    forecast_summary: dict[str, str] | None = None,
    headcount_summary: dict[str, object] | None = None,
    forecast_30min_rows: list[dict[str, str]] | None = None,
    prediction_method: str = "",
) -> dict[str, object]:
    return {
        "output_dir": output_dir,
        "preview_path": preview_path,
        "preview_mime": preview_mime,
        "outputs_manifest": outputs_manifest,
        "headcount_now": headcount_now,
        "forecast_next": forecast_next,
        "forecast_busy": forecast_busy,
        "forecast_relief": forecast_relief,
        "metrics_csv": metrics_csv,
        "forecast_csv": forecast_csv,
        "report_md": report_md,
        "preview_mp4": preview_mp4,
        "config_path": config_path,
        "run_id": run_id,
        "timestamp": datetime.now().isoformat(timespec="seconds"),
        "forecast_rows": forecast_rows or [],
        "forecast_summary": forecast_summary or {},
        "headcount_summary": headcount_summary or {},
        "forecast_30min_rows": forecast_30min_rows or [],
        "prediction_method": prediction_method,
    }


def build_outputs_zip(output_dir: Path, *, zip_name: str | None = None) -> Path | None:
    output_dir = output_dir.resolve()
    if not output_dir.exists():
        return None
    matched: list[Path] = []
    for pattern in _ZIP_INCLUDE_PATTERNS:
        matched.extend(path for path in output_dir.glob(pattern) if path.is_file())
    unique: list[Path] = []
    seen: set[Path] = set()
    for path in matched:
        if path not in seen:
            seen.add(path)
            unique.append(path)
    if not unique:
        return None
    zip_path = (output_dir / (zip_name or "outputs_bundle.zip")).resolve()
    with zipfile.ZipFile(zip_path, "w", zipfile.ZIP_DEFLATED) as archive:
        for path in unique:
            archive.write(path, path.relative_to(output_dir).as_posix())
    return zip_path


def parse_forecast_table(forecast_csv: Path) -> list[dict[str, str]]:
    if not forecast_csv.exists():
        return []
    try:
        with forecast_csv.open("r", encoding="utf-8", newline="") as handle:
            reader = csv.DictReader(handle)
            return [{k: (v or "") for k, v in row.items() if k is not None} for row in reader if row]
    except Exception:
        return []


detect_video_mime = lambda path: _VIDEO_PREVIEW_MIME_MAP.get(Path(path).suffix.lower(), "video/mp4")  # noqa: E731
sanitise_display_path = lambda abs_path, repo_root: (  # noqa: E731
    "."
    if Path(abs_path).resolve() == Path(repo_root).resolve()
    else (
        Path(abs_path).resolve().relative_to(Path(repo_root).resolve()).as_posix()
        if Path(repo_root).resolve() in Path(abs_path).resolve().parents
        else Path(abs_path).resolve().name
    )
)
output_dir_file_listing = lambda output_dir: sorted(  # noqa: E731
    path.name for path in Path(output_dir).resolve().iterdir() if path.is_file()
) if Path(output_dir).resolve().exists() else []


def uploaded_video_preview_meta(uploaded_path: str, uploaded_meta: dict[str, object] | None, repo_root: str | Path) -> dict[str, str]:
    path = Path(uploaded_path)
    exists = path.exists()
    if uploaded_meta and "size_bytes" in uploaded_meta:
        size_bytes = int(uploaded_meta["size_bytes"])
    elif exists:
        size_bytes = path.stat().st_size
    else:
        size_bytes = 0
    extension = uploaded_meta.get("ext", path.suffix.lower()) if uploaded_meta else path.suffix.lower()
    if size_bytes >= 1_000_000:
        size_human = f"{size_bytes / 1_000_000:.1f} MB"
    elif size_bytes >= 1_000:
        size_human = f"{size_bytes / 1_000:.1f} KB"
    else:
        size_human = f"{size_bytes} B"

    return {
        "display_path": sanitise_display_path(uploaded_path, repo_root),
        "exists": "yes" if exists else "no",
        "mime": detect_video_mime(path),
        "size_human": size_human,
        "extension": str(extension),
        "filename": path.name,
    }


__all__ = [
    "DiscoveredArtefact",
    "PreviewVideoResult",
    "build_command",
    "build_last_run_payload",
    "build_outputs_zip",
    "create_runtime_config_from_template",
    "detect_video_mime",
    "discover_forecast_csv",
    "discover_metrics_csv",
    "discover_preview_video",
    "discover_report",
    "final_demo_run_readiness",
    "output_dir_file_listing",
    "parse_forecast_table",
    "persist_uploaded_video",
    "resolve_final_demo_run_config",
    "sanitise_display_path",
    "summarize_outcomes",
    "upload_size_guard",
    "uploaded_video_preview_meta",
]
