#!/usr/bin/env python3
"""QueueFlow local Streamlit UI.

Report linkage:
- Chapter 3.5 / 3.6: workflow and artefact flow
- Chapter 4.3: upload-first UI implementation
- Chapter 4.5 / 4.6: queue metrics and short-horizon forecast display

Reference linkage used in report:
- [1] Python standard library docs
- [2] Streamlit API docs
- [11] OpenCV VideoCapture docs
"""
from __future__ import annotations

import subprocess
import sys
from datetime import datetime
from pathlib import Path
import re

import streamlit as st
import yaml

REPO_ROOT = Path(__file__).resolve().parents[1]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from scripts.ui_workflow_files import (
    build_command,
    build_last_run_payload,
    create_runtime_config_from_template,
    discover_forecast_csv,
    discover_metrics_csv,
    discover_preview_video,
    discover_report,
    final_demo_run_readiness,
    parse_forecast_table,
    persist_uploaded_video,
    resolve_final_demo_run_config,
    summarize_outcomes,
    upload_size_guard,
    uploaded_video_preview_meta,
)
from scripts.ui_metrics import compute_headcount_summary, generate_forecast_projection

FINAL_DEMO_CONFIG_REL = "configs/mobile_cam1.yaml"
_SESSION_UPLOAD_KEYS = (
    "uploaded_video_path",
    "uploaded_video_meta",
    "active_runtime_config_path",
    "active_runtime_run_id",
)
_UPLOAD_ALLOWED_TYPES = ["mp4", "mov", "webm", "avi"]
_README_PATH = REPO_ROOT / "README.md"


def _section_between(text: str, start_heading: str, end_heading: str) -> str:
    start = text.find(start_heading)
    if start < 0:
        return ""
    section = text[start:]
    end = section.find(end_heading)
    if end >= 0:
        section = section[:end]
    return section.strip()


def _readme_steps_markdown() -> str:
    # Keep the first-page guidance synced with README so local UI and repo docs
    # always show the same onboarding steps.
    fallback = (
        "1. Launch the Streamlit UI.\n"
        "2. Upload one queue video.\n"
        "3. Run the end-to-end pipeline.\n"
        "4. Review preview, metrics, forecast, recommendations, and report.\n"
        "5. Download artifacts."
    )

    if not _README_PATH.exists():
        return fallback

    try:
        readme = _README_PATH.read_text(encoding="utf-8")
    except Exception:
        return fallback

    numbered_steps = re.findall(r"^\d+\.\s.+$", readme, flags=re.MULTILINE)
    quick_start = _section_between(readme, "## Quick Start", "## Main Entry Points")

    chunks: list[str] = []
    if numbered_steps:
        chunks.append("\n".join(numbered_steps[:5]))
    else:
        chunks.append(fallback)

    if quick_start:
        chunks.append(quick_start)

    return "\n\n".join(chunks).strip()

def _run_command(cmd: list[str], cwd: Path) -> tuple[int, str]:
    # Run backend command as a subprocess so UI can surface stdout/stderr and
    # keep the execution trace inspectable for reviewer-facing demonstrations.
    proc = subprocess.run(cmd, cwd=str(cwd), text=True, capture_output=True)
    out = (proc.stdout or "") + ("\n" if proc.stdout and proc.stderr else "") + (proc.stderr or "")
    return proc.returncode, out.strip()


def _session_text(key: str) -> str:
    return str(st.session_state.get(key, ""))


def _clear_upload_session_state(*, show_warning: bool = True) -> None:
    # Clear upload-bound session keys to avoid stale runtime-config linkage when
    # a user replaces/loses the previously uploaded local file.
    for key in _SESSION_UPLOAD_KEYS:
        st.session_state.pop(key, None)
    if show_warning:
        st.warning("Previously uploaded video is no longer available. Please upload again.")


def _uploaded_file_matches_session(
    *,
    uploaded_name: str,
    file_size: int,
    session_upload_path: str,
    session_upload_meta: dict[str, object],
) -> bool:
    return (
        bool(session_upload_path)
        and Path(session_upload_path).exists()
        and str(session_upload_meta.get("name", "")) == uploaded_name
        and int(session_upload_meta.get("size_bytes", -1)) == file_size
    )


def _ensure_runtime_config(
    *,
    template_config: Path,
    session_upload_path: str,
    session_runtime_cfg: str,
    session_runtime_run_id: str,
    same_upload: bool,
) -> str:
    # Chapter 4.2 method: generate run-specific YAML from a stable template so
    # each uploaded video maps to a reproducible config + output directory.
    should_refresh = (
        session_upload_path
        and (
            not session_runtime_cfg
            or not Path(session_runtime_cfg).exists()
            or not session_runtime_run_id
            or not same_upload
        )
    )
    if not should_refresh:
        return session_runtime_cfg

    runtime_cfg = create_runtime_config_from_template(
        REPO_ROOT,
        template_config=template_config,
        uploaded_video_path=Path(session_upload_path),
        run_id=session_runtime_run_id or datetime.now().strftime("%Y%m%d_%H%M%S"),
        save_preview_video=True,
    )
    session_runtime_cfg = str(runtime_cfg)
    st.session_state["active_runtime_config_path"] = session_runtime_cfg
    return session_runtime_cfg


def _get_video_duration_seconds(video_path: str | Path) -> int:
    # Fast metadata probe for preview UX; falls back to a safe short duration if
    # decoding fails so UI flow remains stable.
    try:
        import cv2

        cap = cv2.VideoCapture(str(video_path))
        if not cap.isOpened():
            return 10
        fps = cap.get(cv2.CAP_PROP_FPS) or 30.0
        frame_count = cap.get(cv2.CAP_PROP_FRAME_COUNT) or 0
        cap.release()
        if fps > 0 and frame_count > 0:
            return max(1, int(frame_count / fps))
    except Exception:
        pass
    return 10


def _queue_movement_label(headcount_summary: dict[str, object]) -> str:
    # Lightweight operational interpretation layer used in UI cards.
    net_flow = headcount_summary.get("net_flow")
    if net_flow is None:
        return "N/A"
    try:
        net = float(str(net_flow))
    except (TypeError, ValueError):
        return "N/A"
    if net <= 0:
        return "Keep moving"
    if net < 5:
        return "Waiting"
    return "Stopping"


def _queueflow_status_label(occupancy: object) -> tuple[str, str]:
    # Threshold bins intentionally prioritize interpretability over complexity,
    # matching the proof-of-concept objective described in the report.
    try:
        count = float(str(occupancy))
    except (TypeError, ValueError):
        return "N/A", "#9ca3af"

    if count <= 30:
        return "Low", "#16a34a"
    if count <= 60:
        return "Medium", "#eab308"
    return "High", "#dc2626"


def _queueflow_status_display(occupancy: object) -> str:
    label, _ = _queueflow_status_label(occupancy)
    if label == "Low":
        return "🟢 Low"
    if label == "Medium":
        return "🟡 Medium"
    if label == "High":
        return "🔴 High"
    return "N/A"


def _whole_video_people_count(headcount_summary: dict[str, object]) -> str:
    for key in ("total_unique_persons", "max_unique_per_window", "total_inflow"):
        value = headcount_summary.get(key)
        if value is None:
            continue
        try:
            numeric_value = float(str(value))
        except (TypeError, ValueError):
            continue
        if numeric_value.is_integer():
            return str(int(numeric_value))
        return f"{numeric_value:.2f}"
    return "N/A"


def _render_status_card(label: str, value: str, color: str) -> None:
    st.markdown(
        (
            '<div style="padding:0.75rem 1rem;border:1px solid rgba(148,163,184,0.35);'
            'border-radius:0.75rem;background:#ffffff;min-height:102px;display:flex;'
            'flex-direction:column;justify-content:center;">'
            f'<div style="font-size:0.9rem;color:#6b7280;margin-bottom:0.35rem;">{label}</div>'
            f'<div style="font-size:1.5rem;font-weight:700;color:{color};">{value}</div>'
            '</div>'
        ),
        unsafe_allow_html=True,
    )


def _forecast_value_by_offset(rows: list[dict[str, str]], offset_min: int) -> str:
    for row in rows:
        try:
            if int(float(str(row.get("t_offset_min", "")))) == offset_min:
                return str(row.get("predicted_occupancy", "N/A"))
        except (TypeError, ValueError):
            continue
    return "N/A"


def _format_queue_count(value: object) -> str:
    try:
        return f"{float(str(value)):.2f}"
    except (TypeError, ValueError):
        return "N/A"


def _forecast_table_rows(last_run: dict[str, object], rows: list[dict[str, str]]) -> list[dict[str, str]]:
    # Normalize output rows to a fixed Now/+10/+20/+30 structure so report
    # screenshots and reviewer walk-throughs remain consistent between runs.
    headcount_summary: dict[str, object] = last_run.get("headcount_summary", {})  
    current_value = headcount_summary.get("current_occupancy", last_run.get("headcount_now", "N/A"))
    table_rows = [
        {
            "Time": "Now",
            "Predicted queue count": _format_queue_count(current_value),
            "Predicted queueflow status": _queueflow_status_display(current_value),
        }
    ]

    for offset_min, label in ((10, "+10 min"), (20, "+20 min"), (30, "+30 min")):
        forecast_value = _forecast_value_by_offset(rows, offset_min)
        table_rows.append(
            {
                "Time": label,
                "Predicted queue count": _format_queue_count(forecast_value),
                "Predicted queueflow status": _queueflow_status_display(forecast_value),
            }
        )

    return table_rows


def _forecast_chart_rows(last_run: dict[str, object], rows: list[dict[str, str]]) -> list[dict[str, float | str]]:
    current_raw = last_run.get("headcount_now", "0")
    try:
        current_occupancy = float(str(current_raw))
    except (TypeError, ValueError):
        current_occupancy = 0.0

    chart_rows: list[dict[str, float | str]] = [
        {
            "Time": "Now",
            "Occupancy": current_occupancy,
        }
    ]

    for offset_min, label in ((10, "+10 min"), (20, "+20 min"), (30, "+30 min")):
        forecast_value = _forecast_value_by_offset(rows, offset_min)
        try:
            predicted_occupancy = float(forecast_value)
        except (TypeError, ValueError):
            predicted_occupancy = current_occupancy
        chart_rows.append(
            {
                "Time": label,
                "Occupancy": predicted_occupancy,
            }
        )

    return chart_rows


def _runtime_output_dir(runtime_cfg: Path) -> Path | None:
    try:
        raw = yaml.safe_load(runtime_cfg.read_text(encoding="utf-8")) or {}
    except Exception:
        return None

    out_dir_text = str(raw.get("output_dir", "")).strip()
    if not out_dir_text:
        return None
    out_dir = Path(out_dir_text)
    if out_dir.is_absolute():
        return out_dir
    return (REPO_ROOT / out_dir).resolve()


def _resolve_run_outputs(output_dir: Path | None) -> tuple[object, object | None, object | None, object | None]:
    if output_dir is None:
        missing_dir = REPO_ROOT / "data" / "processed" / "__missing__"
        return discover_preview_video(missing_dir), None, None, None
    return (
        discover_preview_video(output_dir, prefer_solutions=True),
        discover_metrics_csv(output_dir, prefer_solutions=True),
        discover_forecast_csv(output_dir),
        discover_report(output_dir),
    )


def _resolved_artefact_path(result: object | None, fallback: str) -> str:
    path = getattr(result, "path", None) if result is not None else None
    return str(path) if path else fallback


def _store_last_run(runtime_cfg: Path, run_id: str) -> None:
    outcome = summarize_outcomes(runtime_cfg)
    output_dir = _runtime_output_dir(runtime_cfg)
    preview_result, metrics_result, forecast_result, report_result = _resolve_run_outputs(output_dir)

    metrics_csv = _resolved_artefact_path(metrics_result, outcome.get("metrics_csv", "N/A"))
    forecast_csv = _resolved_artefact_path(forecast_result, outcome.get("forecast_csv", "N/A"))
    report_md = _resolved_artefact_path(report_result, outcome.get("report_md", "N/A"))

    forecast_rows: list[dict[str, str]] = []
    if forecast_csv and forecast_csv != "N/A":
        forecast_rows = parse_forecast_table(Path(forecast_csv))

    headcount_summary = compute_headcount_summary(metrics_csv if metrics_csv != "N/A" else None)
    forecast_30min_rows, prediction_method = generate_forecast_projection(
        headcount_summary,
        horizon_steps=3,
        step_seconds=600,
        existing_forecast_rows=forecast_rows if forecast_rows else None,
        include_now=True,
    )

    st.session_state["last_run"] = build_last_run_payload(
        output_dir=str(output_dir or ""),
        preview_path=str(preview_result.path or ""),
        preview_mime=preview_result.mime or "video/mp4",
        outputs_manifest=[],
        headcount_now=outcome.get("headcount_now", "N/A"),
        forecast_next=outcome.get("forecast_next", "N/A"),
        forecast_busy=outcome.get("forecast_busy", "N/A"),
        forecast_relief=outcome.get("forecast_relief", "N/A"),
        metrics_csv=metrics_csv,
        forecast_csv=forecast_csv,
        report_md=report_md,
        preview_mp4=outcome.get("preview_mp4", "N/A"),
        config_path="",
        run_id=run_id,
        forecast_rows=forecast_rows,
        forecast_summary={},
        headcount_summary=headcount_summary,
        forecast_30min_rows=forecast_30min_rows,
        prediction_method=prediction_method,
    )


def _render_uploaded_video_section(active_upload_path: str) -> None:
    preview_info = uploaded_video_preview_meta(active_upload_path, st.session_state.get("uploaded_video_meta"), REPO_ROOT)
    st.subheader("2. Preview uploaded video")
    st.video(active_upload_path, format=preview_info["mime"])
    c1, c2, c3 = st.columns(3)
    c1.metric("Clip", preview_info["filename"])
    c2.metric("Size", preview_info["size_human"])
    c3.metric("Format", preview_info["extension"])


def _render_forecast_metrics(rows: list[dict[str, str]]) -> None:
    predicted_30min = _forecast_value_by_offset(rows, 30)
    c1, c2, c3, c4 = st.columns(4)
    c1.metric("Predicted +10 min occupancy", _forecast_value_by_offset(rows, 10))
    c2.metric("Predicted +20 min occupancy", _forecast_value_by_offset(rows, 20))
    c3.metric("Predicted +30 min occupancy", predicted_30min)
    c4.metric("Predicted queueflow status", _queueflow_status_display(predicted_30min))


def _run_analysis_steps(runtime_cfg: Path, *, preview_seconds: int, run_id: str) -> None:
    steps = [
        ("sanity", "Checking video"),
        ("qc", "Preparing quality check"),
        ("preview", "Preparing analysed preview"),
        ("run_all", "Running full analysis"),
    ]
    status = st.empty()

    for step_index, (step_key, step_label) in enumerate(steps, 1):
        status.info(f"Step {step_index}/{len(steps)}: {step_label}…")
        cmd = build_command(
            step_key=step_key,
            python_executable=sys.executable,
            repo_root=REPO_ROOT,
            config_path=runtime_cfg,
            preview_seconds=preview_seconds,
        )
        rc, output = _run_command(cmd, REPO_ROOT)
        if rc == 0:
            continue

        status.error(f"Analysis stopped during: {step_label}")
        st.error("The analysis could not complete for this video. Please try another short clip.")
        if output:
            st.caption(output.splitlines()[-1])
        return

    status.success("Analysis completed successfully ✅")
    _store_last_run(runtime_cfg, run_id)


def _handle_uploaded_file(uploaded: object | None, template_config: Path) -> None:
    if uploaded is None:
        return

    file_bytes = uploaded.getvalue()
    size_ok, size_msg = upload_size_guard(len(file_bytes))
    if not size_ok:
        st.error(size_msg)
        return

    session_upload_path = _session_text("uploaded_video_path")
    session_upload_meta = st.session_state.get("uploaded_video_meta") or {}
    session_runtime_cfg = _session_text("active_runtime_config_path")
    session_runtime_run_id = _session_text("active_runtime_run_id")
    same_upload = _uploaded_file_matches_session(
        uploaded_name=uploaded.name,
        file_size=len(file_bytes),
        session_upload_path=session_upload_path,
        session_upload_meta=session_upload_meta,
    )

    if not same_upload:
        saved_video, upload_meta = persist_uploaded_video(REPO_ROOT, filename=uploaded.name, content=file_bytes)
        session_upload_path = str(saved_video)
        session_upload_meta = upload_meta
        session_runtime_run_id = datetime.now().strftime("%Y%m%d_%H%M%S")
        st.session_state["uploaded_video_path"] = session_upload_path
        st.session_state["uploaded_video_meta"] = upload_meta
        st.session_state["active_runtime_run_id"] = session_runtime_run_id
        st.success("Video uploaded successfully.")

    _ensure_runtime_config(
        template_config=template_config,
        session_upload_path=session_upload_path,
        session_runtime_cfg=session_runtime_cfg,
        session_runtime_run_id=session_runtime_run_id,
        same_upload=same_upload,
    )


def _render_results(last_run: dict[str, object]) -> None:
    st.subheader("4. Results")

    preview_path = str(last_run.get("preview_path", ""))
    preview_mime = str(last_run.get("preview_mime", "video/mp4"))
    if preview_path and Path(preview_path).exists():
        st.markdown("### 🎬 Analysed preview")
        st.video(preview_path, format=preview_mime)
    else:
        st.info("Analysed preview will appear here after the run completes.")

    st.markdown("### 📊 Queue metrics")
    st.markdown("🟢 Low <= 30 &nbsp;&nbsp; 🟡 Medium <= 60 &nbsp;&nbsp; 🔴 High <= 100")
    headcount_summary: dict[str, object] = last_run.get("headcount_summary", {})  # type: ignore[assignment]
    current_occupancy = headcount_summary.get("current_occupancy", last_run.get("headcount_now", "N/A"))
    queueflow_status, queueflow_color = _queueflow_status_label(current_occupancy)
    total_people_counted = _whole_video_people_count(headcount_summary)
    c1, c2, c3 = st.columns(3)
    c1.metric("Total people counted", total_people_counted)
    c2.metric("Total inflow", str(headcount_summary.get("total_inflow", "N/A")))
    c3.metric("Total outflow", str(headcount_summary.get("total_outflow", "N/A")))

    c4, c5 = st.columns(2)
    with c4:
        _render_status_card("Queueflow status", queueflow_status, queueflow_color)
    with c5:
        _render_status_card("Queue trend status", _queue_movement_label(headcount_summary), "#111827")


def _render_forecast(last_run: dict[str, object]) -> None:
    forecast_30min_rows: list[dict[str, str]] = last_run.get("forecast_30min_rows", []) 
    if not forecast_30min_rows:
        return

    st.subheader("5. Forecast")
    st.caption("This table shows the predicted queue count for the next 30 minutes.")
    _render_forecast_metrics(forecast_30min_rows)

    table_rows = _forecast_table_rows(last_run, forecast_30min_rows)
    try:
        import pandas as pd

        st.table(pd.DataFrame(table_rows))
    except Exception:
        st.table(table_rows)

    try:
        import pandas as pd

        chart_rows = _forecast_chart_rows(last_run, forecast_30min_rows)
        st.line_chart(pd.DataFrame(chart_rows).set_index("Time"))
    except Exception:
        pass


def main() -> None:
    st.set_page_config(page_title="QueueFlow Local UI", page_icon="📊", layout="wide")
    st.title("QueueFlow Final Demo")
    st.subheader("0. README Steps")
    st.markdown(_readme_steps_markdown())
    st.divider()

    # Streamlit auto-generates an extension hint (includes MPEG4 alias for mp4).
    # Hide it and present a strict, explicit supported-format caption instead.
    st.markdown(
        """
        <style>
        [data-testid="stFileUploaderDropzoneInstructions"] small {
            display: none;
        }
        </style>
        """,
        unsafe_allow_html=True,
    )

    template_config = REPO_ROOT / FINAL_DEMO_CONFIG_REL
    if not template_config.exists():
        st.error(f"Final demo template not found: {FINAL_DEMO_CONFIG_REL}")
        st.stop()

    st.subheader("1. Upload queue video")
    uploaded = st.file_uploader(
        "Upload short queue video",
        type=_UPLOAD_ALLOWED_TYPES,
        accept_multiple_files=False,
        label_visibility="collapsed",
    )
    st.caption("Supported formats: MP4, MOV, WEBM, AVI")

    active_upload_path = _session_text("uploaded_video_path")
    if active_upload_path and not Path(active_upload_path).exists():
        _clear_upload_session_state()

    _handle_uploaded_file(uploaded, template_config)

    active_upload_path = _session_text("uploaded_video_path")
    active_runtime_cfg_path = _session_text("active_runtime_config_path")
    active_runtime_cfg = Path(active_runtime_cfg_path) if active_runtime_cfg_path and Path(active_runtime_cfg_path).exists() else None
    run_ready, _ = final_demo_run_readiness(active_upload_path, active_runtime_cfg_path)

    if active_upload_path and Path(active_upload_path).exists():
        _render_uploaded_video_section(active_upload_path)

    preview_seconds = _get_video_duration_seconds(active_upload_path) if active_upload_path and Path(active_upload_path).exists() else 10
    st.subheader("3. Run analysis")
    if not run_ready:
        st.info("Upload a video to begin.")

    if st.button("Run final demo flow", type="primary", disabled=not run_ready):
        run_id = _session_text("active_runtime_run_id") or datetime.now().strftime("%Y%m%d_%H%M%S")
        st.session_state["active_runtime_run_id"] = run_id

        try:
            runtime_cfg = resolve_final_demo_run_config(template_config, active_runtime_cfg)
        except Exception as exc:
            st.error(str(exc))
            st.stop()

        _run_analysis_steps(runtime_cfg, preview_seconds=preview_seconds, run_id=run_id)

    last_run = st.session_state.get("last_run")
    if isinstance(last_run, dict):
        _render_results(last_run)
        _render_forecast(last_run)


main()
