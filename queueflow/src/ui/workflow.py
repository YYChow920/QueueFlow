from __future__ import annotations

import csv
from dataclasses import dataclass
from datetime import datetime
import json
import os
from pathlib import Path
import platform
import shlex
import re
from datetime import date
import uuid
import zipfile

import yaml


@dataclass(frozen=True)
class UiStep:
    key: str
    title: str
    description: str
    script_rel: str | None
    needs_config: bool


@dataclass(frozen=True)
class StepGuide:
    before_run: list[str]
    what_happens: list[str]
    common_issues: list[str]


@dataclass(frozen=True)
class ReportCard:
    markdown: str
    json_text: str


@dataclass(frozen=True)
class RunSummary:
    run_id: str
    video_id: str
    output_dir: str
    headcount_now: str
    forecast_next: str
    forecast_busy: str
    forecast_relief: str
    metrics_csv: str
    forecast_csv: str
    report_md: str


@dataclass(frozen=True)
class PreviewVideoResult:
    path: Path | None
    reason: str
    mime: str
    filename: str


def prd_steps() -> list[UiStep]:
    return [
        UiStep(
            key="sanity",
            title="1) Sanity Check",
            description="Validate config path and required inputs before running heavy steps.",
            script_rel="scripts/00_sanity_check_inputs.py",
            needs_config=True,
        ),
        UiStep(
            key="first_frame",
            title="2) Export First Frame",
            description="Export first frame for ROI/line calibration.",
            script_rel="scripts/02_export_first_frame.py",
            needs_config=True,
        ),
        UiStep(
            key="qc",
            title="3) Video QC",
            description="Inspect clip quality and generate QC summary JSON.",
            script_rel="scripts/03_inspect_video_qc.py",
            needs_config=True,
        ),
        UiStep(
            key="preview",
            title="4) Overlay Preview",
            description="Render a short preview clip with ROI/line overlays.",
            script_rel="scripts/03_preview_overlay.py",
            needs_config=True,
        ),
        UiStep(
            key="run_all",
            title="5) End-to-End Pipeline",
            description="Run vision -> forecast -> recommend -> report using selected config.",
            script_rel="scripts/run_all.py",
            needs_config=True,
        ),
        UiStep(
            key="writeup",
            title="6) Generate Thesis Write-up",
            description="Generate docs/thesis snippets from latest thesis results pack.",
            script_rel="scripts/30_generate_evaluation_writeup.py",
            needs_config=False,
        ),
        UiStep(
            key="appendix",
            title="7) Build Appendix Pack",
            description="Build appendix folder + zip locally (DOCX/PDF disabled by default).",
            script_rel="scripts/31_build_appendix_pack.py",
            needs_config=False,
        ),
        UiStep(
            key="local_release_assets",
            title="8) Prepare Local Release Assets",
            description="Create stable local asset names (appendix_pack.zip, thesis_results.zip).",
            script_rel="scripts/32_pick_latest_pack.py",
            needs_config=False,
        ),
    ]


def discover_configs(repo_root: Path) -> list[Path]:
    cfg_dir = repo_root / "configs"
    if not cfg_dir.exists():
        return []
    return sorted(p for p in cfg_dir.glob("*.yaml") if p.is_file())


def build_command(
    *,
    step_key: str,
    python_executable: str,
    repo_root: Path,
    config_path: Path | None,
    preview_seconds: int = 10,
    extra_args: str = "",
) -> list[str]:
    key = step_key.strip().lower()
    cmd: list[str]

    if key == "sanity":
        _require_config(config_path, key)
        cmd = [python_executable, str(repo_root / "scripts/00_sanity_check_inputs.py"), "--config", str(config_path)]
    elif key == "first_frame":
        _require_config(config_path, key)
        cmd = [python_executable, str(repo_root / "scripts/02_export_first_frame.py"), "--config", str(config_path)]
    elif key == "qc":
        _require_config(config_path, key)
        cmd = [python_executable, str(repo_root / "scripts/03_inspect_video_qc.py"), "--config", str(config_path)]
    elif key == "preview":
        _require_config(config_path, key)
        cmd = [
            python_executable,
            str(repo_root / "scripts/03_preview_overlay.py"),
            "--config",
            str(config_path),
            "--max-seconds",
            str(preview_seconds),
        ]
    elif key == "run_all":
        _require_config(config_path, key)
        cmd = [python_executable, str(repo_root / "scripts/run_all.py"), "--config", str(config_path)]
    elif key == "writeup":
        cmd = [python_executable, str(repo_root / "scripts/30_generate_evaluation_writeup.py")]
    elif key == "appendix":
        cmd = [python_executable, str(repo_root / "scripts/31_build_appendix_pack.py"), "--docx=off", "--pdf=off"]
    elif key == "local_release_assets":
        cmd = [
            python_executable,
            str(repo_root / "scripts/32_pick_latest_pack.py"),
            "--out_dir",
            "data/processed/release_assets_tmp",
            "--copy-appendix-zip",
            "--appendix-zip-name",
            "appendix_pack.zip",
            "--make-results-zip",
            "--results-zip-name",
            "thesis_results.zip",
            "--copy-docx",
            "--copy-pdf",
            "--github-output",
            "data/processed/release_assets_tmp/outputs.env",
        ]
    else:
        raise ValueError(f"Unknown step_key: {step_key}")

    extra = shlex.split(extra_args.strip()) if extra_args.strip() else []
    return cmd + extra


def command_to_shell(cmd: list[str]) -> str:
    return " ".join(shlex.quote(part) for part in cmd)


def output_hints(step_key: str) -> list[str]:
    key = step_key.strip().lower()
    hints: dict[str, list[str]] = {
        "sanity": ["Validates input/output paths and required config fields."],
        "first_frame": ["<output_dir>/first_frame.jpg"],
        "qc": ["<output_dir>/qc/video_qc_<video_id>.json"],
        "preview": ["<output_dir>/preview_<video_id>.mp4"],
        "run_all": [
            "<output_dir>/metrics_<video_id>.csv",
            "<output_dir>/forecast_<video_id>.csv",
            "<output_dir>/recommendations_<video_id>.json",
            "<output_dir>/report_<video_id>.md",
        ],
        "writeup": ["docs/thesis/evaluation.md", "docs/thesis/figure_captions.md", "docs/thesis/table_notes.md"],
        "appendix": ["data/processed/thesis_appendix_pack/<timestamp>/", "data/processed/thesis_appendix_pack/<timestamp>.zip"],
        "local_release_assets": [
            "data/processed/release_assets_tmp/appendix_pack.zip",
            "data/processed/release_assets_tmp/thesis_results.zip",
            "data/processed/release_assets_tmp/outputs.env",
        ],
    }
    return hints.get(key, [])


def step_guide(step_key: str) -> StepGuide:
    key = step_key.strip().lower()
    guides: dict[str, StepGuide] = {
        "sanity": StepGuide(
            before_run=["Select a config YAML.", "Ensure input video path in config is correct."],
            what_happens=["Checks required fields and paths.", "Shows actionable errors if config/video path is invalid."],
            common_issues=["Input video does not exist.", "Config missing required keys."],
        ),
        "first_frame": StepGuide(
            before_run=["Sanity step should pass first."],
            what_happens=["Reads first frame and writes first_frame.jpg to output_dir."],
            common_issues=["OpenCV decode failure for unsupported/broken video."],
        ),
        "qc": StepGuide(
            before_run=["Use a real clip when possible (2–5 min preferred)."],
            what_happens=["Runs quality checks and writes QC JSON."],
            common_issues=["Very short clip -> too_short/very_short warnings."],
        ),
        "preview": StepGuide(
            before_run=["Set ROI/entry/exit lines in config.", "Pick a small max-seconds first (e.g., 10)."],
            what_happens=["Creates overlay preview clip for visual calibration."],
            common_issues=["Wrong line direction -> inflow/outflow looks reversed."],
        ),
        "run_all": StepGuide(
            before_run=["Preview should look reasonable before full run."],
            what_happens=["Runs vision -> forecast -> recommend -> report."],
            common_issues=["Too little data -> forecast eval can be sparse or empty."],
        ),
        "writeup": StepGuide(
            before_run=["Need at least one thesis results pack under data/processed/thesis_results/."],
            what_happens=["Generates docs/thesis/*.md snippets."],
            common_issues=["No results pack found."],
        ),
        "appendix": StepGuide(
            before_run=["Run write-up first.", "Keep docx/pdf off for predictable local build."],
            what_happens=["Builds appendix folder and a deterministic zip."],
            common_issues=["Missing docs/thesis/evaluation.md."],
        ),
        "local_release_assets": StepGuide(
            before_run=["Need appendix zip and thesis results generated first."],
            what_happens=["Copies/creates stable local asset names in release_assets_tmp."],
            common_issues=["No appendix zip found in thesis_appendix_pack."],
        ),
    }
    return guides.get(key, StepGuide(before_run=[], what_happens=[], common_issues=[]))


def onboarding_checklist() -> list[str]:
    return [
        "Option A (quick start): use public demo config configs/demo_voa_queue.yaml (no private upload needed).",
        "Option B (your own clip): put your video under data/raw_videos/ and update input_video_path in your config.",
        "Run steps in order: Sanity -> First Frame -> QC -> Preview -> Run All.",
        "Share only derived outputs (CSV/JSON/MD/zip), not raw/private videos/manifests.",
    ]


def config_runtime_summary(config_path: Path) -> dict[str, str]:
    try:
        raw = yaml.safe_load(config_path.read_text(encoding="utf-8")) or {}
    except Exception:
        return {
            "config": str(config_path),
            "video_id": "(unreadable)",
            "input_video_path": "(unreadable)",
            "input_exists": "no",
            "output_dir": "(unreadable)",
        }

    repo_root = _infer_project_root_from_config(config_path.resolve())
    video_id = str(raw.get("video_id", ""))
    input_video = str(raw.get("input_video_path", ""))
    output_dir = str(raw.get("output_dir", ""))

    input_path = Path(input_video)
    if input_video and not input_path.is_absolute():
        input_path = (repo_root / input_video).resolve()

    return {
        "config": str(config_path),
        "video_id": video_id or "(missing)",
        "input_video_path": input_video or "(missing)",
        "input_exists": "yes" if input_video and input_path.exists() else "no",
        "output_dir": output_dir or "(missing)",
    }


def _require_config(config_path: Path | None, step_key: str) -> None:
    if config_path is None:
        raise ValueError(f"config_path is required for step: {step_key}")


# ---------------------------------------------------------------------------
# P16.14 — Upload persistence + size guardrails
# ---------------------------------------------------------------------------

_UPLOAD_SIZE_LIMIT_BYTES: int = 200 * 1024 * 1024  # 200 MB (matches Streamlit default)

_ALLOWED_VIDEO_EXTENSIONS: set[str] = {".mp4", ".mov", ".m4v", ".webm", ".avi"}


def persist_uploaded_video(
    repo_root: Path,
    *,
    filename: str,
    content: bytes,
) -> tuple[Path, dict[str, object]]:
    """Write uploaded bytes to a deterministic runtime directory.

    Path layout::

        data/raw_videos/runtime_uploads/<YYYYMMDD>/<uuid4>/<safe_filename>

    Returns ``(abs_path, meta)`` where *meta* is a JSON-serialisable dict
    with keys ``name``, ``size_bytes``, ``ext``.
    """
    safe_name = _safe_filename(filename)
    ext = Path(safe_name).suffix.lower() or ".mp4"
    day_str = datetime.now().strftime("%Y%m%d")
    uid = str(uuid.uuid4())
    upload_dir = repo_root / "data" / "raw_videos" / "runtime_uploads" / day_str / uid
    upload_dir.mkdir(parents=True, exist_ok=True)
    out_path = (upload_dir / safe_name).resolve()
    out_path.write_bytes(content)
    meta: dict[str, object] = {
        "name": filename,
        "size_bytes": len(content),
        "ext": ext,
    }
    return out_path, meta


def save_uploaded_video(repo_root: Path, *, filename: str, content: bytes, run_id: str | None = None) -> Path:
    """Backward-compatible wrapper around :func:`persist_uploaded_video`.

    Returns only the absolute path (same interface as before P16.14).
    """
    abs_path, _meta = persist_uploaded_video(repo_root, filename=filename, content=content)
    return abs_path


def upload_size_guard(
    size_bytes: int,
    *,
    limit_bytes: int = _UPLOAD_SIZE_LIMIT_BYTES,
) -> tuple[bool, str]:
    """Check whether *size_bytes* is within the upload limit.

    Returns ``(ok, message)``.  When *ok* is ``False``, *message* contains
    actionable instructions for the user.
    """
    if size_bytes <= limit_bytes:
        return True, ""
    limit_mb = limit_bytes / (1024 * 1024)
    file_mb = size_bytes / (1024 * 1024)
    msg = (
        f"File is too large ({file_mb:.1f} MB). "
        f"Upload limit is {limit_mb:.0f} MB. "
        "Use a shorter clip (2–5 min recommended), or switch to 'Local file path' mode. "
        "To raise the limit, set server.maxUploadSize in .streamlit/config.toml."
    )
    return False, msg


def validate_local_video_path(path_str: str) -> tuple[bool, Path | None, str]:
    """Validate a user-provided local video path.

    Returns ``(ok, resolved_path_or_None, message)``.
    """
    path_str = path_str.strip()
    if not path_str:
        return False, None, "No path provided."
    p = Path(path_str).expanduser()
    if not p.is_absolute():
        return False, None, f"Path must be absolute: {path_str}"
    if not p.exists():
        return False, None, f"File does not exist: {p}"
    if not p.is_file():
        return False, None, f"Path is not a file: {p}"
    ext = p.suffix.lower()
    if ext not in _ALLOWED_VIDEO_EXTENSIONS:
        return False, None, (
            f"Unsupported extension '{ext}'. "
            f"Allowed: {', '.join(sorted(_ALLOWED_VIDEO_EXTENSIONS))}"
        )
    return True, p.resolve(), ""


def cleanup_runtime_upload(upload_dir: Path, *, allowed_base: Path) -> bool:
    """Delete *upload_dir* if it is under *allowed_base*.

    Returns ``True`` if deletion succeeded, ``False`` otherwise.
    Safety: only deletes when *upload_dir* is strictly inside *allowed_base*.
    """
    import shutil

    try:
        upload_resolved = upload_dir.resolve()
        base_resolved = allowed_base.resolve()
        # Must be strictly inside (not equal to) the base
        if upload_resolved == base_resolved:
            return False
        upload_resolved.relative_to(base_resolved)  # raises ValueError if not inside
    except (ValueError, OSError):
        return False
    if not upload_resolved.exists():
        return False
    try:
        shutil.rmtree(upload_resolved)
        return True
    except Exception:
        return False


def runtime_uploads_disk_usage(repo_root: Path) -> dict[str, object]:
    """Return disk-usage summary for ``data/raw_videos/runtime_uploads/``.

    Keys: ``total_bytes``, ``total_human``, ``file_count``, ``folder_count``.
    """
    base = repo_root / "data" / "raw_videos" / "runtime_uploads"
    if not base.exists():
        return {"total_bytes": 0, "total_human": "0 B", "file_count": 0, "folder_count": 0}
    total = 0
    files = 0
    folders = 0
    for p in base.rglob("*"):
        if p.is_file():
            total += p.stat().st_size
            files += 1
        elif p.is_dir():
            folders += 1
    return {
        "total_bytes": total,
        "total_human": _human_size(total),
        "file_count": files,
        "folder_count": folders,
    }


def create_runtime_config_from_template(
    repo_root: Path,
    *,
    template_config: Path,
    uploaded_video_path: Path,
    run_id: str | None = None,
    save_preview_video: bool = True,
) -> Path:
    rid = run_id or datetime.now().strftime("%Y%m%d_%H%M%S")
    raw = yaml.safe_load(template_config.read_text(encoding="utf-8")) or {}
    if not isinstance(raw, dict):
        raise ValueError("Template config is not a YAML mapping")

    rel_video = uploaded_video_path.resolve().relative_to(repo_root.resolve()).as_posix()
    output_dir_rel = f"data/processed/on_location_{rid}"

    raw["input_video_path"] = rel_video
    raw["output_dir"] = output_dir_rel
    raw["save_preview_video"] = save_preview_video

    # P16.24: Enforce 30-min forecast bins (4 x 30min = 2h) for on-location runs
    raw["forecast_bin_seconds"] = 1800
    raw.setdefault("forecast_horizon_seconds", 7200)

    runtime_dir = repo_root / "configs/runtime_uploads"
    runtime_dir.mkdir(parents=True, exist_ok=True)
    runtime_cfg = runtime_dir / f"on_location_{rid}.yaml"
    runtime_cfg.write_text(yaml.safe_dump(raw, sort_keys=False, allow_unicode=True), encoding="utf-8")
    return runtime_cfg


def summarize_outcomes(config_path: Path) -> dict[str, str]:
    summary = config_runtime_summary(config_path)
    out_dir_text = summary.get("output_dir", "")
    if not out_dir_text or out_dir_text in {"(missing)", "(unreadable)"}:
        return {
            "headcount_now": "N/A",
            "forecast_next": "N/A",
            "forecast_busy": "N/A",
            "forecast_relief": "N/A",
            "metrics_csv": "N/A",
            "forecast_csv": "N/A",
            "report_md": "N/A",
        }

    project_root = _infer_project_root_from_config(config_path.resolve())
    out_dir = Path(out_dir_text)
    if not out_dir.is_absolute():
        out_dir = (project_root / out_dir).resolve()

    metrics_csv = _latest_match(out_dir, "metrics_*.csv")
    forecast_csv = _latest_match(out_dir, "forecast_*.csv")
    report_md = _latest_match(out_dir, "report_*.md")
    preview_mp4 = _latest_match(out_dir, "preview_*.mp4")

    headcount_now = "N/A"
    if metrics_csv is not None:
        last = _last_csv_row(metrics_csv)
        if last is not None and "occupancy" in last:
            headcount_now = _fmt_float(last.get("occupancy"))

    forecast_next = "N/A"
    forecast_busy = "N/A"
    forecast_relief = "N/A"
    if forecast_csv is not None:
        first = _first_csv_row(forecast_csv)
        if first is not None:
            forecast_next = _fmt_float(first.get("occupancy_pred"))
            forecast_busy = _fmt_float(first.get("occupancy_pred_busy"))
            forecast_relief = _fmt_float(first.get("occupancy_pred_relief"))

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


def summarize_packaging_outputs(repo_root: Path) -> dict[str, str]:
    appendix_root = repo_root / "data/processed/thesis_appendix_pack"
    release_root = repo_root / "data/processed/release_assets_tmp"
    thesis_root = repo_root / "docs/thesis"

    latest_appendix_zip = _latest_match(appendix_root, "*.zip")
    latest_appendix_dir = _latest_appendix_dir(appendix_root)
    stable_appendix_zip = release_root / "appendix_pack.zip"
    stable_results_zip = release_root / "thesis_results.zip"
    outputs_env = release_root / "outputs.env"
    eval_md = thesis_root / "evaluation.md"

    return {
        "evaluation_md": str(eval_md) if eval_md.exists() else "N/A",
        "appendix_dir": str(latest_appendix_dir) if latest_appendix_dir is not None else "N/A",
        "appendix_zip_latest": str(latest_appendix_zip) if latest_appendix_zip is not None else "N/A",
        "appendix_zip_stable": str(stable_appendix_zip) if stable_appendix_zip.exists() else "N/A",
        "thesis_results_zip_stable": str(stable_results_zip) if stable_results_zip.exists() else "N/A",
        "release_outputs_env": str(outputs_env) if outputs_env.exists() else "N/A",
    }


def build_report_card(config_path: Path, *, include_packaging: bool = True) -> ReportCard:
    cfg = config_runtime_summary(config_path)
    run = summarize_outcomes(config_path)
    project_root = _infer_project_root_from_config(config_path.resolve())
    pack = summarize_packaging_outputs(project_root) if include_packaging else {}

    payload: dict[str, object] = {
        "generated_at": datetime.now().isoformat(timespec="seconds"),
        "config": cfg.get("config", "N/A"),
        "video_id": cfg.get("video_id", "N/A"),
        "headcount_now": run.get("headcount_now", "N/A"),
        "forecast_next": run.get("forecast_next", "N/A"),
        "forecast_busy": run.get("forecast_busy", "N/A"),
        "forecast_relief": run.get("forecast_relief", "N/A"),
        "metrics_csv": run.get("metrics_csv", "N/A"),
        "forecast_csv": run.get("forecast_csv", "N/A"),
        "report_md": run.get("report_md", "N/A"),
    }
    if include_packaging:
        payload["packaging"] = pack

    md_lines: list[str] = [
        "# QueueFlow Latest Run Report Card",
        "",
        f"- Generated at: {payload['generated_at']}",
        f"- Config: {payload['config']}",
        f"- video_id: {payload['video_id']}",
        "",
        "## Live outcomes",
        f"- Headcount now: {payload['headcount_now']}",
        f"- Forecast next: {payload['forecast_next']}",
        f"- Forecast busy: {payload['forecast_busy']}",
        f"- Forecast relief: {payload['forecast_relief']}",
        "",
        "## Key artefacts",
        f"- metrics: {payload['metrics_csv']}",
        f"- forecast: {payload['forecast_csv']}",
        f"- report: {payload['report_md']}",
    ]

    if include_packaging:
        md_lines.extend(
            [
                "",
                "## Packaging outputs",
                f"- evaluation.md: {pack.get('evaluation_md', 'N/A')}",
                f"- latest appendix folder: {pack.get('appendix_dir', 'N/A')}",
                f"- latest appendix zip: {pack.get('appendix_zip_latest', 'N/A')}",
                f"- stable appendix zip: {pack.get('appendix_zip_stable', 'N/A')}",
                f"- stable thesis results zip: {pack.get('thesis_results_zip_stable', 'N/A')}",
            ]
        )

    return ReportCard(markdown="\n".join(md_lines).rstrip() + "\n", json_text=json.dumps(payload, ensure_ascii=False, indent=2))


def list_on_location_runs(repo_root: Path, *, limit: int = 10) -> list[RunSummary]:
    processed_root = repo_root / "data/processed"
    if not processed_root.exists():
        return []

    runs = [p for p in processed_root.glob("on_location_*") if p.is_dir()]
    runs.sort(key=lambda p: p.stat().st_mtime, reverse=True)

    out: list[RunSummary] = []
    for run_dir in runs[: max(limit, 0)]:
        run_id = run_dir.name.removeprefix("on_location_")
        metrics_csv = _latest_match(run_dir, "metrics_*.csv")
        forecast_csv = _latest_match(run_dir, "forecast_*.csv")
        report_md = _latest_match(run_dir, "report_*.md")
        video_id = _extract_video_id(metrics_csv)

        headcount_now = "N/A"
        if metrics_csv is not None:
            last = _last_csv_row(metrics_csv)
            if last is not None:
                headcount_now = _fmt_float(last.get("occupancy"))

        forecast_next = "N/A"
        forecast_busy = "N/A"
        forecast_relief = "N/A"
        if forecast_csv is not None:
            first = _first_csv_row(forecast_csv)
            if first is not None:
                forecast_next = _fmt_float(first.get("occupancy_pred"))
                forecast_busy = _fmt_float(first.get("occupancy_pred_busy"))
                forecast_relief = _fmt_float(first.get("occupancy_pred_relief"))

        out.append(
            RunSummary(
                run_id=run_id,
                video_id=video_id,
                output_dir=str(run_dir),
                headcount_now=headcount_now,
                forecast_next=forecast_next,
                forecast_busy=forecast_busy,
                forecast_relief=forecast_relief,
                metrics_csv=str(metrics_csv) if metrics_csv is not None else "N/A",
                forecast_csv=str(forecast_csv) if forecast_csv is not None else "N/A",
                report_md=str(report_md) if report_md is not None else "N/A",
            )
        )

    return out


def compare_run_summaries(a: RunSummary, b: RunSummary) -> dict[str, str]:
    return {
        "run_a": a.run_id,
        "run_b": b.run_id,
        "headcount_delta": _delta_text(a.headcount_now, b.headcount_now),
        "forecast_next_delta": _delta_text(a.forecast_next, b.forecast_next),
        "forecast_busy_delta": _delta_text(a.forecast_busy, b.forecast_busy),
        "forecast_relief_delta": _delta_text(a.forecast_relief, b.forecast_relief),
    }


def filter_run_summaries(
    runs: list[RunSummary],
    *,
    video_id_contains: str = "",
    start_date: date | None = None,
    end_date: date | None = None,
) -> list[RunSummary]:
    vid_kw = video_id_contains.strip().lower()
    out: list[RunSummary] = []
    for r in runs:
        if vid_kw and vid_kw not in r.video_id.lower():
            continue
        run_day = _run_id_to_date(r.run_id)
        if start_date is not None and run_day is not None and run_day < start_date:
            continue
        if end_date is not None and run_day is not None and run_day > end_date:
            continue
        out.append(r)
    return out


def run_summaries_to_csv(runs: list[RunSummary]) -> str:
    headers = [
        "run_id",
        "video_id",
        "headcount_now",
        "forecast_next",
        "forecast_busy",
        "forecast_relief",
        "output_dir",
        "metrics_csv",
        "forecast_csv",
        "report_md",
    ]
    lines = [",".join(headers)]
    for r in runs:
        vals = [
            r.run_id,
            r.video_id,
            r.headcount_now,
            r.forecast_next,
            r.forecast_busy,
            r.forecast_relief,
            r.output_dir,
            r.metrics_csv,
            r.forecast_csv,
            r.report_md,
        ]
        lines.append(",".join(_csv_quote(v) for v in vals))
    return "\n".join(lines) + "\n"


# ---------------------------------------------------------------------------
# P16.10 — Preview video discoverability helpers
# ---------------------------------------------------------------------------

_VIDEO_EXTENSIONS = (".mp4", ".webm", ".avi")

_MIME_MAP: dict[str, str] = {
    ".mp4": "video/mp4",
    ".webm": "video/webm",
    ".avi": "video/x-msvideo",
}


def discover_preview_video(output_dir: Path, *, prefer_solutions: bool = False) -> PreviewVideoResult:
    """Search *output_dir* for known preview video patterns.

    Selection strategy:
    1. Prefer files whose name contains both ``preview`` and ``solutions``
       when *prefer_solutions* is True.
    2. Fall back to any file matching ``preview_*.<mp4|webm|avi>``.
    3. Among candidates, pick the newest by mtime.
    4. If nothing found, return ``path=None`` with a human-readable *reason*.

    All returned paths are absolute (``Path.resolve()``).
    """
    output_dir = output_dir.resolve()
    if not output_dir.exists():
        return PreviewVideoResult(
            path=None,
            reason=f"Output directory does not exist: {output_dir}",
            mime="",
            filename="",
        )

    candidates: list[Path] = []
    for ext in _VIDEO_EXTENSIONS:
        candidates.extend(output_dir.glob(f"preview_*{ext}"))

    candidates = [p for p in candidates if p.is_file()]
    if not candidates:
        return PreviewVideoResult(
            path=None,
            reason=(
                "Preview not generated. Check save_preview_video flag in config "
                "or run: python scripts/03_preview_overlay.py --config <cfg> --max-seconds 10"
            ),
            mime="",
            filename="",
        )

    if prefer_solutions:
        solutions_cands = [p for p in candidates if "solutions" in p.name.lower()]
        if solutions_cands:
            candidates = solutions_cands

    # newest mtime wins
    best = max(candidates, key=lambda p: p.stat().st_mtime)
    best = best.resolve()
    ext = best.suffix.lower()
    mime = _MIME_MAP.get(ext, "video/mp4")
    return PreviewVideoResult(path=best, reason="", mime=mime, filename=best.name)


def build_outputs_manifest(output_dir: Path) -> list[dict[str, str]]:
    """Return a list of ``{name, size}`` dicts for every file in *output_dir*.

    Useful for showing the user where outputs went.
    """
    output_dir = output_dir.resolve()
    if not output_dir.exists():
        return []
    entries: list[dict[str, str]] = []
    for p in sorted(output_dir.iterdir()):
        if p.is_file():
            size_bytes = p.stat().st_size
            entries.append({"name": p.name, "size": _human_size(size_bytes)})
    return entries


def format_preview_download_meta(preview: PreviewVideoResult) -> dict[str, str]:
    """Return metadata dict suitable for driving an ``st.download_button``.

    Keys: ``filename``, ``mime``, ``exists`` ("yes"/"no"), ``path``.
    """
    if preview.path is None or not preview.path.exists():
        return {
            "filename": "",
            "mime": "",
            "exists": "no",
            "path": "",
        }
    return {
        "filename": preview.filename,
        "mime": preview.mime,
        "exists": "yes",
        "path": str(preview.path),
    }


def _human_size(nbytes: int) -> str:
    for unit in ("B", "KB", "MB", "GB"):
        if nbytes < 1024:
            return f"{nbytes:.1f} {unit}" if unit != "B" else f"{nbytes} B"
        nbytes /= 1024  # type: ignore[assignment]
    return f"{nbytes:.1f} TB"


# ---------------------------------------------------------------------------
# P16.11 — UI run persistence + outputs manager helpers
# ---------------------------------------------------------------------------

# Safe include patterns for the outputs zip (derived-only; no raw video).
_ZIP_INCLUDE_PATTERNS: list[str] = [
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
    """Build a JSON-serialisable dict to store in ``st.session_state["last_run"]``.

    All values are plain strings/lists so the dict survives Streamlit reruns
    without pickling issues.
    """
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


def open_folder_command(folder_path: str) -> str:
    """Return a shell command string to open *folder_path* in the OS file manager.

    macOS → ``open``, Windows → ``explorer``, Linux → ``xdg-open``.
    """
    system = platform.system()
    quoted = shlex.quote(folder_path)
    if system == "Darwin":
        return f"open {quoted}"
    if system == "Windows":
        # shlex.quote uses single-quotes which Windows doesn't like;
        # fall back to double-quotes.
        return f'explorer "{folder_path}"'
    return f"xdg-open {quoted}"


def build_outputs_zip(output_dir: Path, *, zip_name: str | None = None) -> Path | None:
    """Create a zip of derived outputs inside *output_dir*.

    Only files matching ``_ZIP_INCLUDE_PATTERNS`` are included.
    Raw videos (large .mp4/.webm/.avi that are NOT preview files) and
    private manifests are excluded to keep the zip safe for sharing.

    Returns the absolute ``Path`` of the created zip, or ``None`` if
    *output_dir* doesn't exist or has no matching files.
    """
    output_dir = output_dir.resolve()
    if not output_dir.exists():
        return None

    matched: list[Path] = []
    for pat in _ZIP_INCLUDE_PATTERNS:
        matched.extend(p for p in output_dir.glob(pat) if p.is_file())
    # deduplicate while preserving order
    seen: set[Path] = set()
    unique: list[Path] = []
    for p in matched:
        if p not in seen:
            seen.add(p)
            unique.append(p)

    if not unique:
        return None

    name = zip_name or f"outputs_bundle.zip"
    zip_path = (output_dir / name).resolve()
    with zipfile.ZipFile(zip_path, "w", zipfile.ZIP_DEFLATED) as zf:
        for p in unique:
            arcname = p.relative_to(output_dir).as_posix()
            zf.write(p, arcname)
    return zip_path


def _safe_filename(name: str) -> str:
    safe = re.sub(r"[^A-Za-z0-9._-]", "_", name.strip())
    return safe or "uploaded_video.mp4"


def _latest_match(base: Path, pattern: str) -> Path | None:
    if not base.exists():
        return None
    cands = sorted((p for p in base.glob(pattern) if p.is_file()), key=lambda p: p.stat().st_mtime, reverse=True)
    return cands[0] if cands else None


def _latest_appendix_dir(base: Path) -> Path | None:
    if not base.exists():
        return None
    cands = sorted((p for p in base.glob("*") if p.is_dir()), key=lambda p: p.stat().st_mtime, reverse=True)
    return cands[0] if cands else None


def _first_csv_row(path: Path) -> dict[str, str] | None:
    with path.open("r", encoding="utf-8", newline="") as f:
        r = csv.DictReader(f)
        return next(r, None)


def _last_csv_row(path: Path) -> dict[str, str] | None:
    last: dict[str, str] | None = None
    with path.open("r", encoding="utf-8", newline="") as f:
        for row in csv.DictReader(f):
            last = row
    return last


def _fmt_float(v: str | None) -> str:
    if v is None or v == "":
        return "N/A"
    try:
        return f"{float(v):.2f}"
    except Exception:
        return "N/A"


def _delta_text(a: str, b: str) -> str:
    try:
        da = float(a)
        db = float(b)
        return f"{(db - da):+.2f}"
    except Exception:
        return "N/A"


def _extract_video_id(metrics_csv: Path | None) -> str:
    if metrics_csv is None:
        return "N/A"
    m = re.match(r"^metrics_(.+)\.csv$", metrics_csv.name)
    return m.group(1) if m else "N/A"


def _run_id_to_date(run_id: str) -> date | None:
    m = re.match(r"^(\d{8})_\d{6}$", run_id)
    if not m:
        return None
    s = m.group(1)
    try:
        return date(int(s[0:4]), int(s[4:6]), int(s[6:8]))
    except Exception:
        return None


def _csv_quote(v: str) -> str:
    if any(ch in v for ch in [",", '"', "\n"]):
        return '"' + v.replace('"', '""') + '"'
    return v


# ---------------------------------------------------------------------------
# P16.12 — Forecast panel helpers
# ---------------------------------------------------------------------------

# Thresholds for queue-state classification (occupancy count).
_STATE_THRESHOLDS: dict[str, tuple[float, float]] = {
    "Low": (0.0, 5.0),
    "Moderate": (5.0, 15.0),
    "High": (15.0, 30.0),
    "Critical": (30.0, float("inf")),
}


def queue_state_badge(occupancy: float) -> str:
    """Return a human-readable state badge for the given *occupancy* count.

    Ranges: Low (0–5), Moderate (5–15), High (15–30), Critical (30+).
    Returns ``"N/A"`` for non-finite values.
    """
    import math

    if not math.isfinite(occupancy):
        return "N/A"
    for label, (lo, hi) in _STATE_THRESHOLDS.items():
        if lo <= occupancy < hi:
            return label
    return "Critical"


def parse_forecast_table(forecast_csv: Path) -> list[dict[str, str]]:
    """Parse a forecast CSV into a list of row dicts.

    Gracefully handles missing columns and malformed rows — any row that
    cannot be read is silently skipped.  Returns an empty list if the file
    is missing, empty, or entirely unreadable.
    """
    if not forecast_csv.exists():
        return []
    try:
        rows: list[dict[str, str]] = []
        with forecast_csv.open("r", encoding="utf-8", newline="") as f:
            reader = csv.DictReader(f)
            for row in reader:
                # Skip completely empty / None-keyed rows
                cleaned = {k: (v or "") for k, v in row.items() if k is not None}
                if cleaned:
                    rows.append(cleaned)
        return rows
    except Exception:
        return []


_DEFAULT_STEP_SECONDS = 900  # 15 min — only used when nothing else is available


def build_forecast_summary(
    forecast_rows: list[dict[str, str]],
    *,
    step_seconds: int | None = None,
    bin_seconds: int | None = None,
) -> dict[str, str]:
    """Derive headline stats from parsed forecast rows.

    ``step_seconds`` (or its alias ``bin_seconds``) is resolved in priority:
    1. Explicit *step_seconds* / *bin_seconds* argument (from config).
    2. A ``bin_seconds`` or ``step_seconds`` column in the first forecast row.
    3. Fallback ``_DEFAULT_STEP_SECONDS`` (900 s), marked ``assumed``.

    Returns a dict with:
    - ``peak_occupancy``, ``peak_step``, ``time_to_peak``
    - ``current_state``, ``peak_state``
    - ``num_steps``
    - ``step_seconds``: actual value used (string)
    - ``step_seconds_source``: ``"config"`` | ``"csv"`` | ``"assumed"``
    """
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

    # --- resolve effective step_seconds ---
    eff_seconds: int | None = step_seconds or bin_seconds
    source = "config" if eff_seconds else None

    if eff_seconds is None:
        # Try auto-detect from CSV columns
        first = forecast_rows[0]
        for col in ("bin_seconds", "step_seconds"):
            raw = first.get(col, "")
            if raw:
                try:
                    eff_seconds = int(float(raw))
                    source = "csv"
                    break
                except (ValueError, TypeError):
                    pass

    if eff_seconds is None:
        eff_seconds = _DEFAULT_STEP_SECONDS
        source = "assumed"

    # --- scan rows for peak ---
    best_val = -1.0
    best_step = "1"
    first_val = 0.0
    for i, row in enumerate(forecast_rows):
        try:
            val = float(row.get("occupancy_pred", "0"))
        except (ValueError, TypeError):
            val = 0.0
        if i == 0:
            first_val = val
        if val > best_val:
            best_val = val
            best_step = row.get("horizon_step", str(i + 1))

    # --- time_to_peak ---
    try:
        step_int = int(float(best_step))
        total_sec = step_int * eff_seconds
        mins = total_sec // 60
        if mins < 60:
            time_label = f"{mins} min"
        else:
            h = mins // 60
            m = mins % 60
            time_label = f"{h}h {m}min" if m else f"{h}h"
    except (ValueError, TypeError):
        time_label = f"step {best_step}"

    return {
        "peak_occupancy": f"{best_val:.2f}" if best_val >= 0 else "N/A",
        "peak_step": str(best_step),
        "time_to_peak": time_label,
        "current_state": queue_state_badge(first_val),
        "peak_state": queue_state_badge(best_val),
        "num_steps": str(len(forecast_rows)),
        "step_seconds": str(eff_seconds),
        "step_seconds_source": source or "assumed",
    }


def _infer_project_root_from_config(config_path: Path) -> Path:
    parent = config_path.parent
    if parent.name == "configs" and parent.parent.exists():
        return parent.parent
    if parent.name == "runtime_uploads" and parent.parent.name == "configs" and parent.parent.parent.exists():
        return parent.parent.parent
    return config_path.parents[1] if len(config_path.parents) > 1 else parent


# ---------------------------------------------------------------------------
# P16.16 — Run history index (JSON file) + cleanup helpers
# ---------------------------------------------------------------------------

_HISTORY_MAX_ENTRIES: int = 10
_HISTORY_REL_PATH: str = "data/processed/ui_history/history.json"

# Directories that are safe targets for output deletion.
_SAFE_DELETE_BASES: tuple[str, ...] = (
    "data/processed/",
    "data/raw_videos/runtime_uploads/",
)


@dataclass(frozen=True)
class HistoryEntry:
    """One row in the lightweight JSON run-history index."""
    run_id: str
    timestamp: str
    clip_name: str
    config_path: str
    output_dir: str
    backend: str
    headcount_now: str
    forecast_next: str
    forecast_busy: str
    forecast_relief: str
    peak_occupancy: str
    peak_state: str
    time_to_peak: str


def _history_path(repo_root: Path) -> Path:
    return repo_root / _HISTORY_REL_PATH


def read_history_index(repo_root: Path) -> list[dict[str, str]]:
    """Read the JSON history index and return a list of entry dicts.

    Returns an empty list if the file is missing or malformed.
    """
    hp = _history_path(repo_root)
    if not hp.exists():
        return []
    try:
        data = json.loads(hp.read_text(encoding="utf-8"))
        if isinstance(data, list):
            return data  # type: ignore[no-any-return]
        return []
    except Exception:
        return []


def write_history_entry(
    repo_root: Path,
    entry: dict[str, str],
    *,
    max_entries: int = _HISTORY_MAX_ENTRIES,
) -> list[dict[str, str]]:
    """Append *entry* to the JSON history index and return the updated list.

    Keeps at most *max_entries* (newest first).  Duplicates by ``run_id``
    are replaced rather than appended.
    """
    entries = read_history_index(repo_root)
    # Remove any existing entry with the same run_id
    rid = entry.get("run_id", "")
    entries = [e for e in entries if e.get("run_id") != rid]
    entries.insert(0, entry)
    entries = entries[:max(max_entries, 1)]
    hp = _history_path(repo_root)
    hp.parent.mkdir(parents=True, exist_ok=True)
    hp.write_text(json.dumps(entries, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    return entries


def _resolve_entry_path(raw: str, repo_root: Path) -> Path:
    """Resolve a possibly repo-relative path from a history entry."""
    p = Path(raw)
    if not p.is_absolute():
        p = repo_root / p
    return p


def build_history_entry(
    *,
    run_id: str,
    config_path: str,
    output_dir: str,
    clip_name: str,
    outcome: dict[str, str],
    forecast_summary: dict[str, str],
    backend: str = "ultralytics",
    repo_root: Path | None = None,
    headcount_summary: dict[str, object] | None = None,
    prediction_method: str = "",
    forecast_30min_rows: list[dict[str, str]] | None = None,
) -> dict[str, str]:
    """Build a lightweight dict suitable for :func:`write_history_entry`.

    When *repo_root* is provided, ``output_dir`` and ``config_path`` are
    stored as repo-relative POSIX paths so history entries remain portable.
    """
    # Optionally convert to repo-relative
    _out = output_dir
    _cfg = config_path
    if repo_root is not None:
        try:
            _out = Path(output_dir).resolve().relative_to(repo_root.resolve()).as_posix()
        except (ValueError, OSError):
            pass
        try:
            _cfg = Path(config_path).resolve().relative_to(repo_root.resolve()).as_posix()
        except (ValueError, OSError):
            pass

    entry: dict[str, str] = {
        "run_id": run_id,
        "timestamp": datetime.now().isoformat(timespec="seconds"),
        "clip_name": clip_name,
        "config_path": str(_cfg),
        "output_dir": str(_out),
        "backend": backend,
        "headcount_now": outcome.get("headcount_now", "N/A"),
        "forecast_next": outcome.get("forecast_next", "N/A"),
        "forecast_busy": outcome.get("forecast_busy", "N/A"),
        "forecast_relief": outcome.get("forecast_relief", "N/A"),
        "peak_occupancy": forecast_summary.get("peak_occupancy", "N/A"),
        "peak_state": forecast_summary.get("peak_state", "N/A"),
        "time_to_peak": forecast_summary.get("time_to_peak", "N/A"),
        "prediction_method": prediction_method,
    }
    # Embed P16.18 enrichment as JSON strings for safe storage
    if headcount_summary is not None:
        entry["headcount_summary_json"] = json.dumps(
            headcount_summary, ensure_ascii=False, default=str,
        )
    if forecast_30min_rows:
        entry["forecast_30min_json"] = json.dumps(
            forecast_30min_rows, ensure_ascii=False, default=str,
        )
    return entry


def safe_delete_output_dir(
    target: Path,
    *,
    repo_root: Path,
) -> tuple[bool, str]:
    """Delete *target* only if it is strictly inside a safe base directory.

    Returns ``(ok, message)``.
    """
    import shutil

    try:
        target_resolved = target.resolve()
        repo_resolved = repo_root.resolve()
        rel = target_resolved.relative_to(repo_resolved)
    except (ValueError, OSError):
        return False, f"Path is outside the repo root: {target}"

    rel_posix = rel.as_posix() + "/"
    allowed = any(rel_posix.startswith(base) for base in _SAFE_DELETE_BASES)
    if not allowed:
        return False, (
            f"Refusing to delete '{rel.as_posix()}' — "
            f"only paths under {', '.join(_SAFE_DELETE_BASES)} are allowed."
        )
    if not target_resolved.exists():
        return False, f"Path does not exist: {target_resolved}"
    # Extra safety: must not equal the safe-base itself
    for base in _SAFE_DELETE_BASES:
        if rel_posix.rstrip("/") == base.rstrip("/"):
            return False, f"Cannot delete the base directory itself: {base}"
    try:
        shutil.rmtree(target_resolved)
        return True, f"Deleted: {target_resolved}"
    except Exception as exc:
        return False, f"Deletion failed: {exc}"


def delete_history_entry(
    repo_root: Path,
    run_id: str,
    *,
    also_delete_outputs: bool = False,
) -> tuple[bool, str]:
    """Remove *run_id* from the JSON index (and optionally its output dir).

    Returns ``(ok, message)``.
    """
    entries = read_history_index(repo_root)
    match = [e for e in entries if e.get("run_id") == run_id]
    if not match:
        return False, f"run_id '{run_id}' not found in history."

    entry = match[0]
    out_msg_parts: list[str] = []

    if also_delete_outputs:
        out_dir = entry.get("output_dir", "")
        if out_dir:
            resolved = _resolve_entry_path(out_dir, repo_root)
            ok, msg = safe_delete_output_dir(resolved, repo_root=repo_root)
            out_msg_parts.append(msg)
            if not ok:
                return False, msg

    remaining = [e for e in entries if e.get("run_id") != run_id]
    hp = _history_path(repo_root)
    hp.parent.mkdir(parents=True, exist_ok=True)
    hp.write_text(json.dumps(remaining, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    out_msg_parts.append(f"Removed '{run_id}' from history index.")
    return True, " ".join(out_msg_parts)


def prune_history(
    repo_root: Path,
    *,
    keep: int = 3,
    also_delete_outputs: bool = False,
) -> tuple[int, list[str]]:
    """Keep the newest *keep* entries; remove the rest.

    Returns ``(deleted_count, messages)``.
    """
    entries = read_history_index(repo_root)
    if len(entries) <= keep:
        return 0, ["Nothing to prune."]

    to_remove = entries[keep:]
    to_keep = entries[:keep]
    msgs: list[str] = []
    deleted = 0

    for entry in to_remove:
        rid = entry.get("run_id", "?")
        if also_delete_outputs:
            out_dir = entry.get("output_dir", "")
            if out_dir:
                resolved = _resolve_entry_path(out_dir, repo_root)
                ok, msg = safe_delete_output_dir(resolved, repo_root=repo_root)
                msgs.append(f"{rid}: {msg}")
        deleted += 1
        msgs.append(f"Removed '{rid}' from index.")

    hp = _history_path(repo_root)
    hp.parent.mkdir(parents=True, exist_ok=True)
    hp.write_text(json.dumps(to_keep, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    return deleted, msgs


def load_run_from_history(
    repo_root: Path,
    entry: dict[str, str],
) -> dict[str, object]:
    """Reconstruct a *last_run*-style payload from a history entry.

    Re-reads forecast CSV, preview video, and manifest from disk so the
    user can view past results without reprocessing.
    """
    raw_output_dir = entry.get("output_dir", "")
    raw_config_path = entry.get("config_path", "")
    run_id = entry.get("run_id", "")

    # Resolve possibly repo-relative paths to absolute
    output_dir = str(_resolve_entry_path(raw_output_dir, repo_root)) if raw_output_dir else ""
    config_path = str(_resolve_entry_path(raw_config_path, repo_root)) if raw_config_path else ""

    # Re-derive outcomes from disk
    manifest: list[dict[str, str]] = []
    preview_path = ""
    preview_mime = "video/mp4"
    fc_rows: list[dict[str, str]] = []
    fc_summary: dict[str, str] = {}

    if output_dir and Path(output_dir).exists():
        od = Path(output_dir)
        manifest = build_outputs_manifest(od)
        pv = discover_preview_video(od, prefer_solutions=True)
        if pv.path is not None:
            preview_path = str(pv.path)
            preview_mime = pv.mime

    # Re-read forecast if available
    forecast_csv = entry.get("forecast_csv", "")
    if not forecast_csv or forecast_csv == "N/A":
        # Try to discover from output_dir
        if output_dir and Path(output_dir).exists():
            fc_match = _latest_match(Path(output_dir), "forecast_*.csv")
            if fc_match is not None:
                forecast_csv = str(fc_match)

    if forecast_csv and forecast_csv != "N/A" and Path(forecast_csv).exists():
        fc_rows = parse_forecast_table(Path(forecast_csv))
        fc_summary = build_forecast_summary(fc_rows)

    # Restore P16.18 enrichment from JSON strings if stored
    hc_summary: dict[str, object] | None = None
    hc_json = entry.get("headcount_summary_json", "")
    if hc_json:
        try:
            hc_summary = json.loads(hc_json)
        except (json.JSONDecodeError, TypeError):
            pass

    fc30_rows: list[dict[str, str]] | None = None
    fc30_json = entry.get("forecast_30min_json", "")
    if fc30_json:
        try:
            fc30_rows = json.loads(fc30_json)
        except (json.JSONDecodeError, TypeError):
            pass

    return build_last_run_payload(
        output_dir=output_dir,
        preview_path=preview_path,
        preview_mime=preview_mime,
        outputs_manifest=manifest,
        headcount_now=entry.get("headcount_now", "N/A"),
        forecast_next=entry.get("forecast_next", "N/A"),
        forecast_busy=entry.get("forecast_busy", "N/A"),
        forecast_relief=entry.get("forecast_relief", "N/A"),
        metrics_csv=entry.get("metrics_csv", "N/A"),
        forecast_csv=forecast_csv if forecast_csv else "N/A",
        report_md=entry.get("report_md", "N/A"),
        preview_mp4=entry.get("preview_mp4", "N/A"),
        config_path=config_path,
        run_id=run_id,
        forecast_rows=fc_rows,
        forecast_summary=fc_summary,
        headcount_summary=hc_summary,
        forecast_30min_rows=fc30_rows,
        prediction_method=entry.get("prediction_method", ""),
    )


# ---------------------------------------------------------------------------
# P16.18 — Headcount summary + 30-min forecast projection
# ---------------------------------------------------------------------------


def compute_headcount_summary(
    metrics_csv_path: Path | str | None,
) -> dict[str, object]:
    """Compute headcount statistics from a pipeline metrics CSV.

    Returns a JSON-safe dict with keys:
    - ``current_occupancy``, ``avg_occupancy``, ``peak_occupancy``
    - ``total_inflow``, ``total_outflow``, ``net_flow``
    - ``frame_count``

    Missing columns → ``None`` for that metric.
    """
    result: dict[str, object] = {
        "current_occupancy": None,
        "avg_occupancy": None,
        "peak_occupancy": None,
        "total_inflow": None,
        "total_outflow": None,
        "net_flow": None,
        "frame_count": 0,
    }
    if metrics_csv_path is None:
        return result
    p = Path(metrics_csv_path)
    if not p.exists():
        return result

    occupancy_vals: list[float] = []
    inflow_vals: list[float] = []
    outflow_vals: list[float] = []

    try:
        with p.open("r", encoding="utf-8", newline="") as f:
            for row in csv.DictReader(f):
                occ_raw = row.get("occupancy", "")
                if occ_raw:
                    try:
                        occupancy_vals.append(float(occ_raw))
                    except (ValueError, TypeError):
                        pass
                # Inflow / outflow columns (may not exist for all configs)
                for col, target in [("inflow", inflow_vals), ("outflow", outflow_vals)]:
                    v = row.get(col, "")
                    if v:
                        try:
                            target.append(float(v))
                        except (ValueError, TypeError):
                            pass
    except Exception:
        return result

    result["frame_count"] = len(occupancy_vals)
    if occupancy_vals:
        result["current_occupancy"] = round(occupancy_vals[-1], 2)
        result["avg_occupancy"] = round(sum(occupancy_vals) / len(occupancy_vals), 2)
        result["peak_occupancy"] = round(max(occupancy_vals), 2)
    if inflow_vals:
        result["total_inflow"] = round(sum(inflow_vals), 2)
    if outflow_vals:
        result["total_outflow"] = round(sum(outflow_vals), 2)
    if result["total_inflow"] is not None and result["total_outflow"] is not None:
        result["net_flow"] = round(result["total_inflow"] - result["total_outflow"], 2)  # type: ignore[operator]

    return result


def generate_forecast_projection(
    headcount_summary: dict[str, object],
    *,
    horizon_steps: int = 4,
    step_seconds: int = 1800,
    existing_forecast_rows: list[dict[str, str]] | None = None,
) -> tuple[list[dict[str, str]], str]:
    """Generate a 30-min-interval projection table.

    Strategy:
    1. If *existing_forecast_rows* has ≥4 rows, resample/aggregate to
       exactly *horizon_steps* rows at *step_seconds* intervals.
    2. Otherwise, fall back to rate-based forward projection using
       inflow/outflow rates from the headcount summary (or clip-wide average).

    Returns ``(rows, method)`` where *method* is ``"ml"`` or ``"projection"``.
    Each row is a JSON-safe dict with keys:
    - ``t_offset_min``, ``predicted_occupancy``, ``state``
    """
    # --- attempt to resample existing ML forecast rows ---
    if existing_forecast_rows and len(existing_forecast_rows) >= 2:
        try:
            resampled = _resample_forecast_to_steps(
                existing_forecast_rows,
                horizon_steps=horizon_steps,
                step_seconds=step_seconds,
            )
            if len(resampled) == horizon_steps:
                return resampled, "ml"
        except Exception:
            pass  # fall through to projection

    # --- rate-based forward projection ---
    current_occ = float(headcount_summary.get("current_occupancy") or 0)  # type: ignore[arg-type]
    total_in = headcount_summary.get("total_inflow")
    total_out = headcount_summary.get("total_outflow")
    frame_count = int(headcount_summary.get("frame_count") or 1)  # type: ignore[arg-type]

    # Estimate per-second rates (assume ~5 fps from metrics sampling)
    if total_in is not None and total_out is not None:
        # Rough clip duration: frame_count / 5 fps
        clip_dur = max(frame_count / 5.0, 1.0)
        in_rate = float(total_in) / clip_dur  # type: ignore[arg-type]
        out_rate = float(total_out) / clip_dur  # type: ignore[arg-type]
    else:
        in_rate = 0.0
        out_rate = 0.0

    rows: list[dict[str, str]] = []
    occ = current_occ
    for i in range(1, horizon_steps + 1):
        occ = max(0.0, occ + (in_rate - out_rate) * step_seconds)
        t_min = (i * step_seconds) // 60
        rows.append({
            "t_offset_min": str(t_min),
            "predicted_occupancy": f"{occ:.2f}",
            "state": queue_state_badge(occ),
        })
    return rows, "projection"


def _resample_forecast_to_steps(
    fc_rows: list[dict[str, str]],
    *,
    horizon_steps: int,
    step_seconds: int,
) -> list[dict[str, str]]:
    """Resample fine-grained forecast rows to exactly *horizon_steps* at *step_seconds* intervals.

    Assumes ``fc_rows`` have ``horizon_step`` (1-based) and ``occupancy_pred``
    columns, and an optional ``bin_seconds`` / ``step_seconds`` column.
    """
    if not fc_rows:
        return []

    # Determine original bin seconds
    first = fc_rows[0]
    orig_bin: float = 0.0
    for col in ("bin_seconds", "step_seconds"):
        raw = first.get(col, "")
        if raw:
            try:
                orig_bin = float(raw)
                break
            except (ValueError, TypeError):
                pass
    if orig_bin <= 0:
        orig_bin = _DEFAULT_STEP_SECONDS

    # Build (time_seconds, occ_pred) list
    points: list[tuple[float, float]] = []
    for row in fc_rows:
        try:
            step_idx = float(row.get("horizon_step", "0"))
            occ_val = float(row.get("occupancy_pred", "0"))
            t = step_idx * orig_bin
            points.append((t, occ_val))
        except (ValueError, TypeError):
            continue

    if not points:
        return []

    # Interpolate at target times
    result: list[dict[str, str]] = []
    for i in range(1, horizon_steps + 1):
        target_t = i * step_seconds
        t_min = (i * step_seconds) // 60
        # Find surrounding points for linear interpolation
        occ = _interpolate(points, target_t)
        result.append({
            "t_offset_min": str(t_min),
            "predicted_occupancy": f"{occ:.2f}",
            "state": queue_state_badge(occ),
        })
    return result


def _interpolate(points: list[tuple[float, float]], target_t: float) -> float:
    """Simple linear interpolation / extrapolation from a sorted (t, v) list."""
    if not points:
        return 0.0
    # Sort by time
    pts = sorted(points, key=lambda p: p[0])
    if target_t <= pts[0][0]:
        return max(0.0, pts[0][1])
    if target_t >= pts[-1][0]:
        return max(0.0, pts[-1][1])
    # Find bracket
    for j in range(len(pts) - 1):
        t0, v0 = pts[j]
        t1, v1 = pts[j + 1]
        if t0 <= target_t <= t1:
            if t1 == t0:
                return max(0.0, v0)
            frac = (target_t - t0) / (t1 - t0)
            return max(0.0, v0 + frac * (v1 - v0))
    return max(0.0, pts[-1][1])


# ---------------------------------------------------------------------------
# P16.19 — Uploaded video preview helpers
# ---------------------------------------------------------------------------

_MIME_MAP: dict[str, str] = {
    ".mp4": "video/mp4",
    ".m4v": "video/mp4",
    ".mov": "video/quicktime",
    ".webm": "video/webm",
    ".avi": "video/x-msvideo",
    ".mkv": "video/x-matroska",
}


def detect_video_mime(path: Path | str) -> str:
    """Return the MIME type for a video file based on its extension.

    Falls back to ``"video/mp4"`` for unknown extensions.
    """
    ext = Path(path).suffix.lower()
    return _MIME_MAP.get(ext, "video/mp4")


def sanitise_display_path(
    abs_path: str | Path,
    repo_root: str | Path,
) -> str:
    """Return a repo-relative display string for *abs_path*.

    If *abs_path* lives under *repo_root*, return the relative portion
    (e.g. ``data/raw_videos/runtime_uploads/clip.mp4``).
    Otherwise return the basename only — never leak a full absolute path.
    """
    ap = Path(abs_path).resolve()
    rr = Path(repo_root).resolve()
    try:
        return ap.relative_to(rr).as_posix()
    except ValueError:
        return ap.name


def uploaded_video_preview_meta(
    uploaded_path: str,
    uploaded_meta: dict[str, object] | None,
    repo_root: str | Path,
) -> dict[str, str]:
    """Build a display-ready dict for the uploaded-video preview panel.

    Returns JSON-safe dict with keys:
    - ``display_path``: repo-relative path (safe for UI display)
    - ``exists``: ``"yes"`` or ``"no"``
    - ``mime``: detected MIME type
    - ``size_human``: e.g. ``"12.3 MB"``
    - ``extension``: e.g. ``".mp4"``
    - ``filename``: basename
    """
    p = Path(uploaded_path)
    exists = p.exists()
    display = sanitise_display_path(uploaded_path, repo_root)

    # Size
    if uploaded_meta and "size_bytes" in uploaded_meta:
        sz = int(uploaded_meta["size_bytes"])  # type: ignore[arg-type]
    elif exists:
        sz = p.stat().st_size
    else:
        sz = 0
    if sz >= 1_000_000:
        size_human = f"{sz / 1_000_000:.1f} MB"
    elif sz >= 1_000:
        size_human = f"{sz / 1_000:.1f} KB"
    else:
        size_human = f"{sz} B"

    ext = uploaded_meta.get("ext", p.suffix.lower()) if uploaded_meta else p.suffix.lower()

    return {
        "display_path": display,
        "exists": "yes" if exists else "no",
        "mime": detect_video_mime(p),
        "size_human": size_human,
        "extension": str(ext),
        "filename": p.name,
    }


# ---------------------------------------------------------------------------
# P16.17 — Doctor diagnostics
# ---------------------------------------------------------------------------


def doctor_diagnostics(repo_root: Path) -> dict[str, object]:
    """Gather environment diagnostics for the Doctor panel.

    Returns a JSON-safe dict with version info, paths, upload-limit
    guidance, and common-fix notes.  Every value is a plain Python
    primitive (str / int / float / bool / list / dict) so it can be
    passed to ``json.dumps`` without custom serialisers.
    """
    diag: dict[str, object] = {}

    # --- Python -----------------------------------------------------------
    import sys as _sys
    diag["python_version"] = _sys.version
    diag["python_executable"] = _sys.executable

    # --- Streamlit --------------------------------------------------------
    try:
        import streamlit as _st  # type: ignore[import-untyped]
        diag["streamlit_version"] = getattr(_st, "__version__", "unknown")
    except ImportError:
        diag["streamlit_version"] = "(not installed)"

    # --- Ultralytics ------------------------------------------------------
    try:
        import ultralytics as _ul  # type: ignore[import-untyped]
        diag["ultralytics_version"] = getattr(_ul, "__version__", "unknown")
    except ImportError:
        diag["ultralytics_version"] = "(not installed)"

    # --- OpenCV -----------------------------------------------------------
    try:
        import cv2  # type: ignore[import-untyped]
        diag["opencv_version"] = getattr(cv2, "__version__", "unknown")
    except ImportError:
        diag["opencv_version"] = "(not installed)"

    # --- ffmpeg -----------------------------------------------------------
    import shutil as _shutil
    diag["ffmpeg_available"] = _shutil.which("ffmpeg") is not None

    # --- Paths ------------------------------------------------------------
    diag["repo_root"] = str(repo_root)
    uploads_dir = repo_root / "data" / "raw_videos" / "runtime_uploads"
    diag["runtime_uploads_dir"] = str(uploads_dir)
    diag["runtime_uploads_exists"] = uploads_dir.exists()
    processed_dir = repo_root / "data" / "processed"
    diag["outputs_dir"] = str(processed_dir)
    diag["outputs_dir_exists"] = processed_dir.exists()

    # --- Upload limit guidance --------------------------------------------
    config_toml = repo_root / ".streamlit" / "config.toml"
    diag["config_toml_exists"] = config_toml.exists()
    max_upload_mb = 200  # Streamlit default
    if config_toml.exists():
        try:
            text = config_toml.read_text(encoding="utf-8")
            import re as _re
            m = _re.search(r"maxUploadSize\s*=\s*(\d+)", text)
            if m:
                max_upload_mb = int(m.group(1))
        except Exception:
            pass
    diag["max_upload_size_mb"] = max_upload_mb
    diag["upload_limit_guidance"] = (
        f"Current upload limit: {max_upload_mb} MB. "
        "To change, edit .streamlit/config.toml → [server] → maxUploadSize = <N>."
    )

    # --- Common fixes -----------------------------------------------------
    diag["common_fixes"] = [
        "Missing ffmpeg: install via `brew install ffmpeg` (macOS) or `apt install ffmpeg` (Linux). "
        "Required for video preview and overlay rendering.",
        "WebM decode errors: ensure OpenCV is built with ffmpeg support, or convert to MP4 first.",
        "ultralytics not found: run `pip install -r requirements.txt`.",
        "Streamlit < 1.37: upgrade with `pip install 'streamlit>=1.37'` for best UX (st.fragment, st.status).",
        "lap build failure on macOS: QueueFlow includes a pure-Python fallback (src/lap.py). "
        "Install Xcode Command Line Tools (`xcode-select --install`) to enable the native C extension.",
    ]

    return diag

# ---------------------------------------------------------------------------
# P16.21 — Cloud-mode detection
# ---------------------------------------------------------------------------

# Streamlit Community Cloud sets several env vars automatically.
# We check the most reliable ones plus an optional config flag.
_CLOUD_ENV_VARS: tuple[str, ...] = (
    "STREAMLIT_SHARING_MODE",    # legacy Community Cloud flag
    "IS_STREAMLIT_CLOUD",        # sometimes set by custom deployments
    "STREAMLIT_SERVER_ADDRESS",  # present on Community Cloud infra
)


def is_cloud_runtime(
    *,
    config_flag: str | None = None,
    env: dict[str, str] | None = None,
) -> bool:
    """Return ``True`` when the app appears to be running on Streamlit Community Cloud.

    Detection strategy (conservative — any one match triggers cloud mode):

    1. *config_flag* — caller may pass the value of a YAML key
       ``ui_runtime`` (``"cloud"`` → cloud, ``"local"`` → local,
       anything else → fall through to env-var check).
    2. Environment variables set by Community Cloud infrastructure.
    """
    if config_flag is not None:
        lowered = config_flag.strip().lower()
        if lowered == "cloud":
            return True
        if lowered == "local":
            return False
        # Unknown value — fall through to env-var detection

    _env = env if env is not None else os.environ
    return any(_env.get(v) for v in _CLOUD_ENV_VARS)


def cloud_upload_warning(max_mb: int = 200) -> str:
    """Return a user-facing warning string about cloud upload constraints."""
    return (
        f"☁️ **Cloud mode** — file uploads are limited to **{max_mb} MB**. "
        "Local-file-path input is disabled because the server cannot access "
        "your filesystem. Use a short clip (2–5 min, 720p) for best results. "
        "Longer or higher-resolution clips may exceed the limit."
    )


def cloud_video_format_warning() -> str:
    """Return a warning about video codec compatibility on cloud browsers."""
    return (
        "⚠️ Some browsers cannot play **.webm** or **.avi** files inline. "
        "For best compatibility, use **.mp4** (H.264) format. "
        "If you upload a non-MP4 file, playback may require downloading."
    )


# ---------------------------------------------------------------------------
# P16.22 — Cross-device video playback reliability
# ---------------------------------------------------------------------------

#: Files up to this size (bytes) are served as raw bytes to ``st.video``
#: for maximum cross-device compatibility.  Larger files fall back to
#: the file-path mode to avoid memory pressure.
VIDEO_BYTES_THRESHOLD: int = 80 * 1024 * 1024  # 80 MB


def video_render_mode(
    path: str | Path,
    *,
    compat_mode: bool = False,
    bytes_threshold: int = VIDEO_BYTES_THRESHOLD,
) -> dict[str, object]:
    """Decide how to pass a video file to ``st.video``.

    Returns a dict with:
    - ``"use_bytes"`` (bool): ``True`` means read file and pass raw bytes.
    - ``"reason"`` (str): human-readable explanation.
    - ``"size_bytes"`` (int): file size on disk (0 if file missing).

    Decision logic:
    1. If file does not exist -> path (nothing to read).
    2. If file <= *bytes_threshold* -> bytes (safer cross-device default).
    3. If file > *bytes_threshold* -> path (to avoid memory spike).
    """
    p = Path(path)
    if not p.exists():
        return {"use_bytes": False, "reason": "file not found", "size_bytes": 0}

    size = p.stat().st_size
    if size <= bytes_threshold:
        return {"use_bytes": True, "reason": "within byte threshold", "size_bytes": size}
    if compat_mode:
        return {
            "use_bytes": False,
            "reason": f"compat mode but file too large ({size} > {bytes_threshold})",
            "size_bytes": size,
        }
    return {"use_bytes": False, "reason": f"file too large ({size} > {bytes_threshold})", "size_bytes": size}


def read_video_bytes_safe(path: str | Path) -> bytes | None:
    """Read a video file into memory, returning ``None`` on any error."""
    try:
        return Path(path).read_bytes()
    except Exception:
        return None


# ---------------------------------------------------------------------------
# P16.24 — Robust artefact discovery
# ---------------------------------------------------------------------------


@dataclass(frozen=True)
class DiscoveredArtefact:
    """Result of searching for a pipeline output file."""
    path: Path | None
    reason: str


def discover_metrics_csv(
    output_dir: Path | str,
    *,
    prefer_solutions: bool = True,
) -> DiscoveredArtefact:
    """Find the best metrics CSV in *output_dir*.

    Preference order (when *prefer_solutions* is True):
    1. ``metrics_solutions_*.csv`` (newest by mtime)
    2. ``metrics_*.csv`` excluding ``binned_metrics_*`` (newest by mtime)

    Returns a :class:`DiscoveredArtefact` with *path* or *reason*.
    """
    od = Path(output_dir).resolve()
    if not od.exists():
        return DiscoveredArtefact(path=None, reason=f"Output directory does not exist: {od}")

    all_metrics = sorted(
        (p for p in od.glob("metrics_*.csv") if p.is_file()),
        key=lambda p: p.stat().st_mtime,
        reverse=True,
    )
    # Exclude binned_ files that might accidentally match (they start with "binned_")
    # Actually metrics_*.csv glob already excludes binned_ since "binned_metrics_" != "metrics_*"
    # But be safe: filter by name prefix
    all_metrics = [p for p in all_metrics if p.name.startswith("metrics_")]

    if not all_metrics:
        return DiscoveredArtefact(
            path=None,
            reason="No metrics_*.csv found in output directory. Pipeline may not have completed.",
        )

    if prefer_solutions:
        solutions = [p for p in all_metrics if "solutions" in p.name.lower()]
        if solutions:
            return DiscoveredArtefact(path=solutions[0], reason="")

    return DiscoveredArtefact(path=all_metrics[0], reason="")


def discover_forecast_csv(output_dir: Path | str) -> DiscoveredArtefact:
    """Find the best forecast CSV in *output_dir*.

    Looks for ``forecast_*.csv`` (newest by mtime).
    """
    od = Path(output_dir).resolve()
    if not od.exists():
        return DiscoveredArtefact(path=None, reason=f"Output directory does not exist: {od}")

    cands = sorted(
        (p for p in od.glob("forecast_*.csv") if p.is_file()),
        key=lambda p: p.stat().st_mtime,
        reverse=True,
    )
    if not cands:
        return DiscoveredArtefact(
            path=None,
            reason="No forecast_*.csv found. Short clips use rate-based projection instead.",
        )
    return DiscoveredArtefact(path=cands[0], reason="")


def discover_report(output_dir: Path | str) -> DiscoveredArtefact:
    """Find the best report markdown in *output_dir*."""
    od = Path(output_dir).resolve()
    if not od.exists():
        return DiscoveredArtefact(path=None, reason=f"Output directory does not exist: {od}")

    cands = sorted(
        (p for p in od.glob("report_*.md") if p.is_file()),
        key=lambda p: p.stat().st_mtime,
        reverse=True,
    )
    if not cands:
        return DiscoveredArtefact(
            path=None,
            reason="No report_*.md found.",
        )
    return DiscoveredArtefact(path=cands[0], reason="")


def discover_recommendations(output_dir: Path | str) -> DiscoveredArtefact:
    """Find the best recommendations file in *output_dir*."""
    od = Path(output_dir).resolve()
    if not od.exists():
        return DiscoveredArtefact(path=None, reason=f"Output directory does not exist: {od}")

    # Try JSON first, then CSV
    for pattern in ("recommendations_*.json", "recommendations_*.csv"):
        cands = sorted(
            (p for p in od.glob(pattern) if p.is_file()),
            key=lambda p: p.stat().st_mtime,
            reverse=True,
        )
        if cands:
            return DiscoveredArtefact(path=cands[0], reason="")

    return DiscoveredArtefact(
        path=None,
        reason="No recommendations_*.json or recommendations_*.csv found.",
    )


def output_dir_file_listing(output_dir: Path | str) -> list[str]:
    """Return a sorted list of filenames in *output_dir* for diagnostics."""
    od = Path(output_dir).resolve()
    if not od.exists():
        return []
    return sorted(p.name for p in od.iterdir() if p.is_file())
