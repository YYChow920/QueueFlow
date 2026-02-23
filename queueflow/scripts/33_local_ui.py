#!/usr/bin/env python3
from __future__ import annotations

import subprocess
import sys
from datetime import datetime
from pathlib import Path

import streamlit as st

# Keep imports consistent with existing scripts.
REPO_ROOT = Path(__file__).resolve().parents[1]
SRC_DIR = REPO_ROOT / "src"
if str(SRC_DIR) not in sys.path:
    sys.path.insert(0, str(SRC_DIR))

from ui.build_info import build_banner_text, get_build_info
from ui.cache import (
    StepTimer,
    cached_build_manifest,
    cached_config_summary,
    cached_parse_forecast_table,
    cached_summarize_outcomes,
)
from ui.streamlit_compat import (
    compat_warnings,
    get_fragment_decorator,
    get_status_context,
)
from ui.workflow import (
    build_forecast_summary,
    build_history_entry,
    build_last_run_payload,
    build_outputs_manifest,
    build_outputs_zip,
    build_report_card,
    cleanup_runtime_upload,
    cloud_upload_warning,
    cloud_video_format_warning,
    compare_run_summaries,
    compute_headcount_summary,
    build_command,
    command_to_shell,
    config_runtime_summary,
    create_runtime_config_from_template,
    delete_history_entry,
    detect_video_mime,
    discover_configs,
    discover_forecast_csv,
    discover_metrics_csv,
    discover_preview_video,
    discover_report,
    doctor_diagnostics,
    DiscoveredArtefact,
    filter_run_summaries,
    format_preview_download_meta,
    generate_forecast_projection,
    is_cloud_runtime,
    list_on_location_runs,
    load_run_from_history,
    onboarding_checklist,
    open_folder_command,
    output_dir_file_listing,
    output_hints,
    parse_forecast_table,
    persist_uploaded_video,
    prd_steps,
    prune_history,
    queue_state_badge,
    read_history_index,
    read_video_bytes_safe,
    run_summaries_to_csv,
    runtime_uploads_disk_usage,
    safe_delete_output_dir,
    sanitise_display_path,
    save_uploaded_video,
    summarize_packaging_outputs,
    summarize_outcomes,
    step_guide,
    upload_size_guard,
    uploaded_video_preview_meta,
    validate_local_video_path,
    video_render_mode,
    write_history_entry,
)

# --- P16.13: Resolve compat shims once at import time ----------------------
_fragment_decorator, _fragment_source = get_fragment_decorator()
_status_context, _status_source = get_status_context()

# --- P16.21: Cloud-mode detection (once at startup) ------------------------
_CLOUD_MODE: bool = is_cloud_runtime()


def _python_executable() -> str:
    return sys.executable


def _run_command(cmd: list[str], cwd: Path) -> tuple[int, str]:
    proc = subprocess.run(cmd, cwd=str(cwd), text=True, capture_output=True)
    out = (proc.stdout or "") + ("\n" if proc.stdout and proc.stderr else "") + (proc.stderr or "")
    return proc.returncode, out.strip()


def _step_button_label(title: str) -> str:
    return f"Run {title}"


def _render_step(step_key: str, title: str, description: str, config_path: Path | None, preview_seconds: int) -> None:
    st.markdown(f"### {title}")
    st.write(description)

    guide = step_guide(step_key)
    col1, col2, col3 = st.columns(3)
    with col1:
        st.caption("Before run")
        for item in guide.before_run:
            st.write(f"- {item}")
    with col2:
        st.caption("What happens")
        for item in guide.what_happens:
            st.write(f"- {item}")
    with col3:
        st.caption("Common issues")
        for item in guide.common_issues:
            st.write(f"- {item}")

    hints = output_hints(step_key)
    if hints:
        st.caption("Expected outputs:")
        for h in hints:
            st.write(f"- {h}")

    extra_args = st.text_input(
        f"Extra args ({step_key})",
        value="",
        help="Optional additional CLI args (advanced users).",
        key=f"extra_{step_key}",
    )

    try:
        cmd = build_command(
            step_key=step_key,
            python_executable=_python_executable(),
            repo_root=REPO_ROOT,
            config_path=config_path,
            preview_seconds=preview_seconds,
            extra_args=extra_args,
        )
        st.code(command_to_shell(cmd), language="bash")
    except Exception as e:
        st.error(str(e))
        return

    if st.button(_step_button_label(title), key=f"run_{step_key}"):
        with st.spinner("Running..."):
            rc, output = _run_command(cmd, REPO_ROOT)
        if rc == 0:
            st.success(f"Done (exit {rc})")
        else:
            st.error(f"Failed (exit {rc})")
        st.text_area("Execution log", value=output, height=220, key=f"log_{step_key}")


# ---------------------------------------------------------------------------
# P16.13: Fragment-wrapped download buttons via compat shim
# ---------------------------------------------------------------------------


def _download_fragment_inner(label: str, data: bytes, file_name: str, mime: str, *, key: str) -> None:
    """Wrap a single download button in a fragment so clicking it won't rerun the whole page."""
    st.download_button(label, data=data, file_name=file_name, mime=mime, key=key)


_download_fragment = _fragment_decorator(_download_fragment_inner)


# ---------------------------------------------------------------------------
# P16.12 — Forecast panel
# ---------------------------------------------------------------------------

_STATE_EMOJI: dict[str, str] = {
    "Low": "🟢",
    "Moderate": "🟡",
    "High": "🟠",
    "Critical": "🔴",
}


def _render_forecast_panel(last_run: dict[str, object], *, key_prefix: str = "fc") -> None:
    """Render a dedicated **Forecast (Next 2 hours)** panel from session-state data."""
    forecast_rows: list[dict[str, str]] = last_run.get("forecast_rows", [])  # type: ignore[assignment]
    summary: dict[str, str] = last_run.get("forecast_summary", {})  # type: ignore[assignment]

    if not forecast_rows and not summary:
        st.info("No forecast data available for this run.")
        return

    st.markdown("---")
    st.subheader("📈 Forecast (Next 2 hours)")

    # --- A) Headline cards ---
    c1, c2, c3, c4 = st.columns(4)
    cur_state = summary.get("current_state", "N/A")
    peak_state = summary.get("peak_state", "N/A")
    c1.metric("Current occupancy", str(last_run.get("headcount_now", "N/A")))
    c2.metric("Predicted peak", summary.get("peak_occupancy", "N/A"))
    c3.metric("Time to peak", summary.get("time_to_peak", "N/A"))
    c4.metric("Peak state", f"{_STATE_EMOJI.get(peak_state, '⚪')} {peak_state}")

    # State badges row
    st.markdown(
        f"**Current state:** {_STATE_EMOJI.get(cur_state, '⚪')} {cur_state}  &nbsp;|&nbsp;  "
        f"**Peak state:** {_STATE_EMOJI.get(peak_state, '⚪')} {peak_state}"
    )

    # --- B) Line chart (hide series whose columns are absent) ---
    if forecast_rows:
        try:
            # Detect which optional columns exist across ALL rows
            has_busy = any("occupancy_pred_busy" in r and r["occupancy_pred_busy"] for r in forecast_rows)
            has_relief = any("occupancy_pred_relief" in r and r["occupancy_pred_relief"] for r in forecast_rows)

            chart_data: list[dict[str, float]] = []
            for row in forecast_rows:
                step_val = float(row.get("horizon_step", "0"))
                pred_val = float(row.get("occupancy_pred", "0"))
                entry: dict[str, float] = {"Step": step_val, "Predicted": pred_val}
                if has_busy:
                    try:
                        entry["Busy threshold"] = float(row["occupancy_pred_busy"])
                    except (KeyError, ValueError, TypeError):
                        pass
                if has_relief:
                    try:
                        entry["Relief threshold"] = float(row["occupancy_pred_relief"])
                    except (KeyError, ValueError, TypeError):
                        pass
                chart_data.append(entry)

            import pandas as pd

            df = pd.DataFrame(chart_data).set_index("Step")
            st.line_chart(df)
        except Exception as chart_err:
            st.warning(f"Could not render forecast chart: {chart_err}")

    # --- C) Forecast table ---
    if forecast_rows:
        with st.expander("Forecast bins (raw data)", expanded=False):
            st.dataframe(forecast_rows, use_container_width=True)

    # --- D) Explanation with actual bin size ---
    num_steps = summary.get("num_steps", "0")
    step_sec = summary.get("step_seconds", "900")
    sec_source = summary.get("step_seconds_source", "assumed")
    try:
        step_min = int(step_sec) // 60
        total_min = int(num_steps) * step_min if num_steps.isdigit() else "?"
    except (ValueError, TypeError):
        step_min = "?"
        total_min = "?"
    source_tag = "" if sec_source == "config" else f" ({sec_source})"
    st.caption(
        f"Forecast horizon: {num_steps} steps × {step_min} min{source_tag} = {total_min} min.  "
        f"Bin size: {step_sec} s{source_tag}.  "
        "Thresholds — Low: 0–5 | Moderate: 5–15 | High: 15–30 | Critical: 30+."
    )


# ---------------------------------------------------------------------------
# P16.11 — Persistent Outputs section (survives Streamlit reruns)
# ---------------------------------------------------------------------------

def _render_outputs_section(last_run: dict[str, object], *, key_prefix: str = "lr") -> None:
    """Render the Outputs panel from a *last_run* session-state dict.

    This function is called on **every** Streamlit rerun when ``last_run``
    exists in ``st.session_state``, so outputs remain visible even when
    the user interacts with other widgets.
    """
    st.markdown("---")
    st.subheader("📂 Outputs from latest run")

    out_dir = str(last_run.get("output_dir", ""))
    preview_path = str(last_run.get("preview_path", ""))
    preview_mime = str(last_run.get("preview_mime", "video/mp4"))
    manifest: list[dict[str, str]] = last_run.get("outputs_manifest", [])  # type: ignore[assignment]

    # A) Output directory path + OS open command
    if out_dir:
        st.markdown("**Output directory**")
        st.code(sanitise_display_path(out_dir, REPO_ROOT), language="text")
        os_cmd = open_folder_command(out_dir)
        st.caption("Open in file manager:")
        st.code(os_cmd, language="bash")
    else:
        st.warning("Output directory could not be determined.")

    # B) Preview player (persisted path)
    if preview_path and Path(preview_path).exists():
        st.markdown("**Preview video path**")
        st.code(sanitise_display_path(preview_path, REPO_ROOT), language="text")

        st.markdown("### 🎬 Analyzed Demo Video")
        st.caption(
            "This preview is annotated with bounding boxes, track IDs, and occupancy overlay "
            "(from YOLO + BoT-SORT/ByteTrack). It is NOT the raw upload."
        )
        # P16.22: prefer bytes for cross-device compatibility
        _vrm = video_render_mode(preview_path, compat_mode=st.session_state.get("video_compat_mode", False))
        if _vrm["use_bytes"]:
            _vb = read_video_bytes_safe(preview_path)
            if _vb is not None:
                st.video(_vb, format=preview_mime)
            else:
                st.video(preview_path, format=preview_mime)
        else:
            st.video(preview_path, format=preview_mime)

        # C) Download preview (fragment-wrapped to avoid full rerun)
        try:
            video_bytes = Path(preview_path).read_bytes()
            _download_fragment(
                f"⬇ Download {Path(preview_path).name}",
                data=video_bytes,
                file_name=Path(preview_path).name,
                mime=preview_mime,
                key=f"{key_prefix}_dl_preview",
            )
        except Exception as dl_err:
            st.warning(f"Could not read preview file for download: {dl_err}")
    else:
        reason = "Preview file not found on disk."
        if not preview_path:
            reason = (
                "Preview not generated. Check save_preview_video flag in config "
                "or run: python scripts/03_preview_overlay.py --config <cfg> --max-seconds 10"
            )
        st.warning(f"Preview video not available: {reason}")
        # Fallback diagnostics
        if manifest:
            st.markdown("**Files in output directory:**")
            for entry in manifest:
                st.write(f"- {entry['name']}  ({entry['size']})")
        st.markdown("**Actionable next steps:**")
        st.write("- Enable `save_preview_video: true` in config.")
        st.write("- Re-run: `python scripts/03_preview_overlay.py --config <cfg> --max-seconds 10`")

    # D) Download ALL outputs as zip
    if out_dir and Path(out_dir).exists():
        zip_path = build_outputs_zip(Path(out_dir))
        if zip_path is not None and zip_path.exists():
            try:
                zip_bytes = zip_path.read_bytes()
                _download_fragment(
                    "📦 Download all outputs (.zip)",
                    data=zip_bytes,
                    file_name=zip_path.name,
                    mime="application/zip",
                    key=f"{key_prefix}_dl_zip",
                )
            except Exception as zip_err:
                st.warning(f"Could not prepare outputs zip: {zip_err}")

    # E) Headcount results (P16.18 — dedicated block)
    st.markdown("### 🧑‍🤝‍🧑 Headcount Results")
    st.caption(
        "Counted via YOLO detection + BoT-SORT/ByteTrack tracking on your uploaded clip. "
        "This is NOT the MOT17 evaluation benchmark."
    )
    hc: dict[str, object] = last_run.get("headcount_summary", {})  # type: ignore[assignment]
    if hc and hc.get("frame_count", 0):
        hc_c1, hc_c2, hc_c3 = st.columns(3)
        hc_c1.metric("Current occupancy", str(hc.get("current_occupancy", "N/A")))
        hc_c2.metric("Average occupancy", str(hc.get("avg_occupancy", "N/A")))
        hc_c3.metric("Peak occupancy", str(hc.get("peak_occupancy", "N/A")))
        hc_c4, hc_c5, hc_c6 = st.columns(3)
        _in = hc.get("total_inflow")
        _out = hc.get("total_outflow")
        _net = hc.get("net_flow")
        if _in is not None:
            hc_c4.metric("Total inflow", str(_in))
        else:
            hc_c4.metric("Total inflow", "N/A")
            hc_c4.caption("Needs entry/exit lines in config")
        if _out is not None:
            hc_c5.metric("Total outflow", str(_out))
        else:
            hc_c5.metric("Total outflow", "N/A")
            hc_c5.caption("Needs entry/exit lines in config")
        if _net is not None:
            hc_c6.metric("Net flow", str(_net))
        else:
            hc_c6.metric("Net flow", "N/A")
    else:
        st.info("Headcount data not yet available. Run the pipeline to compute.")
        # Legacy fallback
        c1, c2, c3 = st.columns(3)
        c1.metric("Headcount now", str(last_run.get("headcount_now", "N/A")))
        c2.metric("Future viewership (next step)", str(last_run.get("forecast_next", "N/A")))
        c3.metric(
            "Future viewership (busy / relief)",
            f"{last_run.get('forecast_busy', 'N/A')} / {last_run.get('forecast_relief', 'N/A')}",
        )

    # F) Generated file list (P16.23: sanitise paths)
    st.write("Generated files:")
    _f_metrics = str(last_run.get('metrics_csv', 'N/A'))
    _f_forecast = str(last_run.get('forecast_csv', 'N/A'))
    _f_report = str(last_run.get('report_md', 'N/A'))
    _f_preview = str(last_run.get('preview_mp4', 'N/A'))
    st.write(f"- metrics: {sanitise_display_path(_f_metrics, REPO_ROOT) if _f_metrics != 'N/A' else 'N/A'}")
    st.write(f"- forecast: {sanitise_display_path(_f_forecast, REPO_ROOT) if _f_forecast != 'N/A' else 'N/A'}")
    st.write(f"- report: {sanitise_display_path(_f_report, REPO_ROOT) if _f_report != 'N/A' else 'N/A'}")
    st.write(f"- preview video: {sanitise_display_path(_f_preview, REPO_ROOT) if _f_preview != 'N/A' else 'N/A'}")

    # G) Output manifest table
    if manifest:
        with st.expander("All files in output directory", expanded=False):
            for entry in manifest:
                st.write(f"- {entry['name']}  ({entry['size']})")


st.set_page_config(page_title="QueueFlow Local UI", page_icon="📊", layout="wide")
st.title("QueueFlow Local Guided Runner")

# P16.23: Build ID banner — shows git SHA, build time, key versions
_build_info = get_build_info(REPO_ROOT)
st.caption(build_banner_text(_build_info))

# P16.13: Show compatibility warnings if running on older Streamlit
for _cw in compat_warnings():
    st.warning(_cw)

# ---------------------------------------------------------------------------
# P16.17 — Doctor diagnostics expander
# ---------------------------------------------------------------------------
with st.expander("🩺 Doctor (environment diagnostics)", expanded=False):
    _diag = doctor_diagnostics(REPO_ROOT)
    _ver_col1, _ver_col2, _ver_col3 = st.columns(3)
    _ver_col1.metric("Python", str(_diag.get("python_version", "?")).split()[0])
    _ver_col2.metric("Streamlit", str(_diag.get("streamlit_version", "?")))
    _ver_col3.metric("Ultralytics", str(_diag.get("ultralytics_version", "?")))

    _ver_col4, _ver_col5, _ver_col6 = st.columns(3)
    _ver_col4.metric("OpenCV", str(_diag.get("opencv_version", "?")))
    _ver_col5.metric("ffmpeg", "✅ found" if _diag.get("ffmpeg_available") else "❌ missing")
    _ver_col6.metric("Upload limit", f"{_diag.get('max_upload_size_mb', '?')} MB")

    st.markdown("**Paths**")
    st.write(f"- Runtime uploads: `{sanitise_display_path(str(_diag.get('runtime_uploads_dir', 'N/A')), REPO_ROOT)}`")
    st.write(f"- Outputs: `{sanitise_display_path(str(_diag.get('outputs_dir', 'N/A')), REPO_ROOT)}`")
    st.write(f"- config.toml: {'✅ exists' if _diag.get('config_toml_exists') else '⚠️ not found (using defaults)'}")

    st.markdown("**Upload limit guidance**")
    st.info(str(_diag.get("upload_limit_guidance", "")))

    # P16.21: Cloud-mode indicator
    st.markdown("**Runtime mode**")
    if _CLOUD_MODE:
        st.warning("☁️ Running in **cloud mode** — local-file-path input is disabled.")
    else:
        st.success("🖥️ Running in **local mode** — all input methods available.")

    # P16.23: Full build info for troubleshooting
    st.markdown("**Build info**")
    import json as _json
    st.code(_json.dumps(_build_info, indent=2), language="json")

    st.markdown("**Common fixes**")
    for _fix in _diag.get("common_fixes", []):
        st.write(f"- {_fix}")

st.subheader("Before you start: what to prepare (upload locally)")
for item in onboarding_checklist():
    st.write(f"- {item}")

with st.expander("What to upload/place locally", expanded=True):
    st.markdown("**Quick start (no private upload):**")
    st.write("- Use `configs/demo_voa_queue.yaml` with public demo clip workflow.")
    st.markdown("**Your own clip:**")
    st.write("- Put video file under `data/raw_videos/` (e.g., `data/raw_videos/my_clip.mp4`).")
    st.write("- Update `input_video_path` in your chosen config YAML.")
    st.write("- Keep raw/private videos local only.")

st.info(
    "Recommended beginner order (PRD runbook): "
    "Sanity Check → Export First Frame → Video QC → Overlay Preview → End-to-End Pipeline."
)

st.subheader("On-location mode (phone video upload + auto run)")
st.markdown("""**Required 4-step operation:**
1. **Step 1 — Upload** a short video (2–5 min phone clip)
2. **Step 2 — Analyze** video viewership (headcount via YOLO + BoT-SORT/ByteTrack)
3. **Step 3 — Display** analyzed demo video with bounding boxes, IDs, and overlay
4. **Step 4 — Predict** future queue flow (4 rows: +30 / +60 / +90 / +120 min)
""")
st.caption("ℹ️ MOT17 is an evaluation benchmark dataset, NOT a model. On-location counting uses YOLO + tracker on your uploaded clip.")

# ---------------------------------------------------------------------------
# P16.14 — Video input mode: Upload file OR Local path
# P16.21 — Cloud mode: disable local-file-path; show cloud warnings
# ---------------------------------------------------------------------------

if _CLOUD_MODE:
    st.info(cloud_upload_warning())
    st.caption(cloud_video_format_warning())
    video_input_mode = "Upload file"
else:
    video_input_mode = st.radio(
        "Video input method",
        options=["Upload file", "Use local file path"],
        index=0,
        horizontal=True,
        help="Upload: saves to disk under data/raw_videos/runtime_uploads/. Local path: use an existing file (bypasses upload size limits).",
    )

uploaded = None
local_path_str = ""
resolved_video_path: Path | None = None

if video_input_mode == "Upload file":
    st.caption(
        "Default upload limit is 200 MB. "
        "To increase, set `server.maxUploadSize` in `.streamlit/config.toml`."
    )
    uploaded = st.file_uploader(
        "Upload phone video",
        type=["mp4", "mov", "m4v", "webm", "avi"],
        accept_multiple_files=False,
        help="Upload a short on-location clip. The file is persisted to data/raw_videos/runtime_uploads/.",
    )
else:
    local_path_str = st.text_input(
        "Local video file path (absolute)",
        value="",
        help="Provide the absolute path to an existing video file on disk. Bypasses upload size limits.",
    )
    if local_path_str:
        ok, vp, msg = validate_local_video_path(local_path_str)
        if ok and vp is not None:
            st.success(f"✅ Valid: {sanitise_display_path(str(vp), REPO_ROOT)}")
            resolved_video_path = vp
        else:
            st.error(msg)

# ---------------------------------------------------------------------------
# P16.19 — Uploaded Video Preview (persists across reruns)
# ---------------------------------------------------------------------------

_up_path = st.session_state.get("uploaded_video_path", "")
if _up_path and Path(_up_path).exists():
    _up_meta = st.session_state.get("uploaded_video_meta")
    _pv_info = uploaded_video_preview_meta(_up_path, _up_meta, REPO_ROOT)
    with st.expander("👀 Uploaded Video Preview", expanded=True):
        # P16.22: prefer bytes for cross-device compatibility
        _up_vrm = video_render_mode(_up_path, compat_mode=st.session_state.get("video_compat_mode", False))
        if _up_vrm["use_bytes"]:
            _up_vb = read_video_bytes_safe(_up_path)
            if _up_vb is not None:
                st.video(_up_vb, format=_pv_info["mime"])
            else:
                st.video(_up_path, format=_pv_info["mime"])
        else:
            st.video(_up_path, format=_pv_info["mime"])
        _pv_c1, _pv_c2, _pv_c3 = st.columns(3)
        _pv_c1.metric("File", _pv_info["filename"])
        _pv_c2.metric("Size", _pv_info["size_human"])
        _pv_c3.metric("Format", _pv_info["extension"])
        st.caption(f"📂 {_pv_info['display_path']}")
        st.caption(
            "This is the **raw uploaded clip** (before analysis). "
            "After running the pipeline, the analyzed demo video with "
            "bounding boxes and occupancy overlay will appear below."
        )
elif _up_path:
    st.warning(
        f"Previously uploaded video no longer found on disk: `{Path(_up_path).name}`. "
        "It may have been cleaned up. Please re-upload."
    )

template_rel = st.selectbox(
    "Runtime config template",
    options=["configs/mobile_cam1.yaml", "configs/demo_voa_queue.yaml"],
    index=0,
    help="Template used to generate a runtime config for this uploaded clip.",
)

auto_preview_seconds = int(
    st.number_input("Auto-run preview max seconds", min_value=1, max_value=120, value=10, step=1, key="auto_preview")
)
auto_include_packaging = st.checkbox(
    "After run_all, also build write-up + appendix + local release assets",
    value=True,
    help="Runs steps 6→8 automatically after the on-location core flow.",
)
auto_generate_preview = st.checkbox(
    "Generate preview video (recommended)",
    value=True,
    help="Ensure the analysis writes a preview MP4 so it can be displayed and downloaded afterwards.",
)

if st.button("Upload + Auto Process (Sanity→QC→Preview→RunAll)"):
    # --- P16.14: Resolve video path from either upload or local path mode ---
    _video_ready = False
    _saved_video: Path | None = None
    run_id = datetime.now().strftime("%Y%m%d_%H%M%S")

    if video_input_mode == "Upload file":
        if uploaded is None:
            st.error("Please upload a video first.")
        else:
            # Size guard
            file_bytes = uploaded.getvalue()
            sz_ok, sz_msg = upload_size_guard(len(file_bytes))
            if not sz_ok:
                st.error(sz_msg)
            else:
                with st.spinner("Saving upload to disk..."):
                    _saved_video, _upload_meta = persist_uploaded_video(
                        REPO_ROOT, filename=uploaded.name, content=file_bytes,
                    )
                st.session_state["uploaded_video_path"] = str(_saved_video)
                st.session_state["uploaded_video_meta"] = _upload_meta
                st.success(f"Saved upload to: `{sanitise_display_path(str(_saved_video), REPO_ROOT)}`")
                st.caption(f"Size: {_upload_meta['size_bytes']:,} bytes | Extension: {_upload_meta['ext']}")
                _video_ready = True
    else:
        # Local path mode
        if resolved_video_path is not None:
            _saved_video = resolved_video_path
            st.session_state["uploaded_video_path"] = str(_saved_video)
            st.session_state["uploaded_video_meta"] = {
                "name": _saved_video.name,
                "size_bytes": _saved_video.stat().st_size,
                "ext": _saved_video.suffix.lower(),
            }
            _video_ready = True
        else:
            st.error("Please enter a valid local video path first.")

    if _video_ready and _saved_video is not None:
        with st.spinner("Preparing runtime config..."):
            runtime_cfg = create_runtime_config_from_template(
                REPO_ROOT,
                template_config=REPO_ROOT / template_rel,
                uploaded_video_path=_saved_video,
                run_id=run_id,
                save_preview_video=auto_generate_preview,
            )

        st.success(f"Runtime config created: {runtime_cfg.relative_to(REPO_ROOT).as_posix()}")
        st.write(f"Video path: {sanitise_display_path(str(_saved_video), REPO_ROOT)}")

        auto_steps = ["sanity", "qc", "preview", "run_all"]
        if auto_include_packaging:
            auto_steps.extend(["writeup", "appendix", "local_release_assets"])

        _STEP_LABELS: dict[str, str] = {
            "sanity": "Sanity Check",
            "qc": "Video QC",
            "preview": "Overlay Preview",
            "run_all": "End-to-End Pipeline",
            "writeup": "Generate Thesis Write-up",
            "appendix": "Build Appendix Pack",
            "local_release_assets": "Prepare Local Release Assets",
        }

        auto_logs: list[str] = []
        pipeline_failed = False
        _timer = StepTimer()
        _timer.start_total()
        with _status_context("Running pipeline…", expanded=True) as status:
            for step_idx, step_key in enumerate(auto_steps, 1):
                label = _STEP_LABELS.get(step_key, step_key)
                status.update(label=f"Step {step_idx}/{len(auto_steps)}: {label}…")
                st.write(f"▶ **{label}**")
                cmd = build_command(
                    step_key=step_key,
                    python_executable=_python_executable(),
                    repo_root=REPO_ROOT,
                    config_path=runtime_cfg,
                    preview_seconds=auto_preview_seconds,
                )
                with _timer.step(step_key):
                    rc, output = _run_command(cmd, REPO_ROOT)
                auto_logs.append(f"$ {command_to_shell(cmd)}\n[exit={rc}]\n{output}\n")
                if rc != 0:
                    st.error(f"Auto flow stopped at '{step_key}' (exit {rc}).")
                    status.update(label=f"❌ Failed at {label}", state="error")
                    pipeline_failed = True
                    break
                st.write(f"✅ {label} done")

            if not pipeline_failed:
                status.update(label="✅ Pipeline completed", state="complete")

        st.text_area("Auto flow log", value="\n".join(auto_logs), height=320)

        if not pipeline_failed:
            # --- P16.15: Store pipeline timing in session_state ------------
            st.session_state["pipeline_timing"] = _timer.summary()

            # --- P16.11 + P16.24: Persist run results via robust discovery -
            outcome = cached_summarize_outcomes(str(runtime_cfg))
            # Resolve output_dir to absolute
            out_dir_text = outcome.get("output_dir", "")
            if not out_dir_text or out_dir_text in {"(missing)", "(unreadable)", "N/A"}:
                cfg_summary = cached_config_summary(str(runtime_cfg))
                out_dir_text = cfg_summary.get("output_dir", "")
            if out_dir_text and out_dir_text not in {"(missing)", "(unreadable)", "N/A"}:
                _od = Path(out_dir_text)
                if not _od.is_absolute():
                    _od = (REPO_ROOT / out_dir_text).resolve()
                out_dir_abs_str = str(_od)
            else:
                out_dir_abs_str = ""

            # P16.24: Use robust discovery helpers (fallback to outcome dict)
            if out_dir_abs_str:
                _d_metrics = discover_metrics_csv(out_dir_abs_str, prefer_solutions=True)
                _d_forecast = discover_forecast_csv(out_dir_abs_str)
                _d_report = discover_report(out_dir_abs_str)
                preview_result = discover_preview_video(Path(out_dir_abs_str), prefer_solutions=True)
                manifest = cached_build_manifest(out_dir_abs_str)
            else:
                _d_metrics = DiscoveredArtefact(path=None, reason="Output directory unknown.")
                _d_forecast = DiscoveredArtefact(path=None, reason="Output directory unknown.")
                _d_report = DiscoveredArtefact(path=None, reason="Output directory unknown.")
                from ui.workflow import PreviewVideoResult
                preview_result = PreviewVideoResult(path=None, reason="Output directory unknown.", mime="", filename="")
                manifest = []

            # Use discovered paths, fall back to outcome dict
            _eff_metrics = str(_d_metrics.path) if _d_metrics.path else outcome.get("metrics_csv", "N/A")
            _eff_forecast = str(_d_forecast.path) if _d_forecast.path else outcome.get("forecast_csv", "N/A")
            _eff_report = str(_d_report.path) if _d_report.path else outcome.get("report_md", "N/A")

            # P16.24: Show discovery diagnostics if artefacts missing
            if not _d_metrics.path or not preview_result.path:
                _files_in_dir = output_dir_file_listing(out_dir_abs_str) if out_dir_abs_str else []
                if _files_in_dir:
                    st.warning(
                        f"Some expected outputs not found. Files in output dir: {', '.join(_files_in_dir[:15])}"
                    )
                if not _d_metrics.path:
                    st.caption(f"Metrics: {_d_metrics.reason}")
                if not preview_result.path:
                    st.caption(f"Preview: {preview_result.reason}")

            # P16.13: Parse forecast table with config-derived bin_seconds
            fc_rows: list[dict[str, str]] = []
            fc_summary: dict[str, str] = {}
            if _eff_forecast and _eff_forecast != "N/A":
                fc_rows = cached_parse_forecast_table(_eff_forecast)
                _cfg_bin_sec: int | None = None
                try:
                    import yaml as _yaml
                    _cfg_raw = _yaml.safe_load(runtime_cfg.read_text(encoding="utf-8")) or {}
                    if "forecast_bin_seconds" in _cfg_raw:
                        _cfg_bin_sec = int(_cfg_raw["forecast_bin_seconds"])
                    elif "forecast_bin_minutes" in _cfg_raw:
                        _cfg_bin_sec = int(_cfg_raw["forecast_bin_minutes"]) * 60
                except Exception:
                    pass
                fc_summary = build_forecast_summary(fc_rows, step_seconds=_cfg_bin_sec)

            # --- P16.18/P16.24: Compute headcount summary + 30-min projection ---
            _hc_summary = compute_headcount_summary(
                _eff_metrics if _eff_metrics != "N/A" else None
            )
            _fc30_rows, _fc30_method = generate_forecast_projection(
                _hc_summary,
                horizon_steps=4,
                step_seconds=1800,
                existing_forecast_rows=fc_rows if fc_rows else None,
            )

            st.session_state["last_run"] = build_last_run_payload(
                output_dir=out_dir_abs_str,
                preview_path=str(preview_result.path) if preview_result.path else "",
                preview_mime=preview_result.mime,
                outputs_manifest=manifest,
                headcount_now=outcome["headcount_now"],
                forecast_next=outcome["forecast_next"],
                forecast_busy=outcome["forecast_busy"],
                forecast_relief=outcome["forecast_relief"],
                metrics_csv=_eff_metrics,
                forecast_csv=_eff_forecast,
                report_md=_eff_report,
                preview_mp4=outcome.get("preview_mp4", "N/A"),
                config_path=str(runtime_cfg),
                run_id=run_id,
                forecast_rows=fc_rows,
                forecast_summary=fc_summary,
                headcount_summary=_hc_summary,
                forecast_30min_rows=_fc30_rows,
                prediction_method=_fc30_method,
            )

            if auto_include_packaging:
                pack = summarize_packaging_outputs(REPO_ROOT)
                st.session_state["last_run"]["packaging"] = pack

            card = build_report_card(runtime_cfg, include_packaging=auto_include_packaging)
            st.session_state["last_run"]["report_card_md"] = card.markdown
            st.session_state["last_run"]["report_card_json"] = card.json_text

            # --- P16.16: Persist to JSON history index + session_state -----
            _clip_name = Path(str(_saved_video)).stem if _saved_video else "unknown"
            _hist_entry = build_history_entry(
                run_id=run_id,
                config_path=str(runtime_cfg),
                output_dir=out_dir_abs_str,
                clip_name=_clip_name,
                outcome=outcome,
                forecast_summary=fc_summary,
                repo_root=REPO_ROOT,
                headcount_summary=_hc_summary,
                prediction_method=_fc30_method,
                forecast_30min_rows=_fc30_rows,
            )
            write_history_entry(REPO_ROOT, _hist_entry)
            # Keep last 10 in session_state
            _sh = st.session_state.get("run_history", [])
            _sh = [e for e in _sh if e.get("run_id") != run_id]
            _sh.insert(0, _hist_entry)
            st.session_state["run_history"] = _sh[:10]

# ---------------------------------------------------------------------------
# P16.14 — Runtime uploads: cleanup + disk usage
# ---------------------------------------------------------------------------
_runtime_base = REPO_ROOT / "data" / "raw_videos" / "runtime_uploads"

with st.expander("Runtime uploads management", expanded=False):
    usage = runtime_uploads_disk_usage(REPO_ROOT)
    st.write(
        f"Disk usage: **{usage['total_human']}** "
        f"({usage['file_count']} file(s) in {usage['folder_count']} folder(s))"
    )

    # Show current session upload path if set
    _sess_upload = st.session_state.get("uploaded_video_path", "")
    if _sess_upload:
        st.info(f"Current session upload: `{sanitise_display_path(_sess_upload, REPO_ROOT)}`")

    if st.button("🗑 Delete runtime uploads for this session", key="cleanup_upload"):
        if _sess_upload:
            _sess_dir = Path(_sess_upload).parent
            ok = cleanup_runtime_upload(_sess_dir, allowed_base=_runtime_base)
            if ok:
                st.success(f"Deleted: {_sess_dir}")
                st.session_state.pop("uploaded_video_path", None)
                st.session_state.pop("uploaded_video_meta", None)
            else:
                st.warning("Could not delete upload folder (may not exist or is outside allowed base).")
        else:
            st.info("No upload to clean up for this session.")

# --- P16.15: Performance expander (pipeline timing) -----------------------
if "pipeline_timing" in st.session_state:
    _pt = st.session_state["pipeline_timing"]
    with st.expander("⏱ Performance", expanded=False):
        _total = _pt.get("pipeline_total_ms", 0)
        st.metric("Pipeline total", f"{_total / 1000:.1f} s")
        _steps_data = _pt.get("steps", [])
        if _steps_data:
            st.markdown("| Step | Time |")
            st.markdown("|------|------|")
            for _s in _steps_data:
                _ms = _s["ms"]
                if _ms >= 1000:
                    _time_str = f"{_ms / 1000:.1f} s"
                else:
                    _time_str = f"{_ms:.0f} ms"
                st.markdown(f"| {_s['name']} | {_time_str} |")

# --- P16.11: Always render Outputs from session_state if available ----------
if "last_run" in st.session_state:
    _lr = st.session_state["last_run"]
    _render_outputs_section(_lr, key_prefix="lr_main")

    # P16.18: 30-min Forecast Projection (always 4 rows)
    _fc30: list[dict[str, str]] = _lr.get("forecast_30min_rows", [])  # type: ignore[assignment]
    _fc30_method: str = str(_lr.get("prediction_method", ""))
    if _fc30:
        st.markdown("---")
        st.subheader("🔮 Forecast Projection (Next 2 Hours)")
        _method_label = "ML resampled" if _fc30_method == "ml" else "Rate-based projection"
        st.caption(f"Method: **{_method_label}** — 4 intervals × 30 min = 2 hours")

        import pandas as pd
        _fc30_df = pd.DataFrame(_fc30)
        _fc30_df.columns = ["Time offset (min)", "Predicted occupancy", "Queue state"]
        st.dataframe(_fc30_df, use_container_width=True, hide_index=True)

        if _fc30_method == "projection":
            st.info(
                "⚠️ Uploaded clip is short, so this uses rate-based forward projection "
                "from observed inflow/outflow rates. For ML-based forecasts, accumulate "
                "longer observation windows or use the batch pipeline."
            )
    else:
        st.info("No 30-min forecast projection available. Run the pipeline to generate.")

    # P16.12: Forecast panel (raw bins)
    _render_forecast_panel(_lr, key_prefix="lr_fc")

    # Packaging summary (if present) — P16.23: sanitise paths
    _pack = _lr.get("packaging")
    if _pack:
        st.markdown("### Packaging summary")
        def _san_pack(v: object) -> str:
            s = str(v) if v else "N/A"
            return sanitise_display_path(s, REPO_ROOT) if s != "N/A" else "N/A"
        st.write(f"- evaluation.md: {_san_pack(_pack.get('evaluation_md'))}")
        st.write(f"- latest appendix folder: {_san_pack(_pack.get('appendix_dir'))}")
        st.write(f"- latest appendix zip: {_san_pack(_pack.get('appendix_zip_latest'))}")
        st.write(f"- stable appendix zip: {_san_pack(_pack.get('appendix_zip_stable'))}")
        st.write(f"- stable thesis results zip: {_san_pack(_pack.get('thesis_results_zip_stable'))}")
        st.write(f"- outputs.env: {_san_pack(_pack.get('release_outputs_env'))}")

    # Report card
    _rc_md = str(_lr.get("report_card_md", ""))
    _rc_json = str(_lr.get("report_card_json", ""))
    if _rc_md:
        st.markdown("### Downloadable report card")
        st.text_area("Report card preview", value=_rc_md, height=240, key="lr_rc_preview")
        _r_id = str(_lr.get("run_id", "run"))
        c_md, c_json = st.columns(2)
        with c_md:
            _download_fragment(
                "Download report_card.md",
                data=_rc_md.encode("utf-8"),
                file_name=f"report_card_{_r_id}.md",
                mime="text/markdown",
                key="lr_dl_rc_md",
            )
        with c_json:
            _download_fragment(
                "Download report_card.json",
                data=_rc_json.encode("utf-8"),
                file_name=f"report_card_{_r_id}.json",
                mime="application/json",
                key="lr_dl_rc_json",
            )

# ---------------------------------------------------------------------------
# P16.16 — Sidebar: Run History + Compare + Cleanup
# P16.22 — Compatibility mode toggle
# ---------------------------------------------------------------------------

with st.sidebar:
    # --- P16.22: Compatibility mode toggle (iOS/Safari) ---
    st.markdown("---")
    _compat_mode = st.checkbox(
        "📱 Compatibility mode (iOS/Safari)",
        value=False,
        key="video_compat_mode",
        help=(
            "When enabled, videos are served as raw bytes instead of file paths. "
            "This improves playback on iOS Safari and some mobile browsers. "
            "Automatically skipped for files larger than 80 MB to avoid memory issues."
        ),
    )

    st.header("📜 Run History")
    _disk_history = read_history_index(REPO_ROOT)
    # Merge disk history into session_state if needed (initial page load)
    if "run_history" not in st.session_state:
        st.session_state["run_history"] = _disk_history[:10]
    _all_hist = st.session_state["run_history"]

    if not _all_hist:
        st.info("No runs recorded yet. Run the pipeline to populate history.")
    else:
        _hist_labels = [
            f"{e.get('run_id', '?')} — {e.get('clip_name', '?')}"
            for e in _all_hist
        ]
        _selected_idx = st.selectbox(
            "Select a past run",
            options=list(range(len(_hist_labels))),
            format_func=lambda i: _hist_labels[i],
            key="hist_select_idx",
        )
        if _selected_idx is not None and 0 <= _selected_idx < len(_all_hist):
            _sel_entry = _all_hist[_selected_idx]
            st.caption(
                f"Clip: {_sel_entry.get('clip_name', 'N/A')}  \n"
                f"Time: {_sel_entry.get('timestamp', 'N/A')}  \n"
                f"Peak: {_sel_entry.get('peak_occupancy', 'N/A')} "
                f"({_sel_entry.get('peak_state', '')})"
            )
            if st.button("Load this run", key="hist_load_btn"):
                _loaded = load_run_from_history(REPO_ROOT, _sel_entry)
                st.session_state["last_run"] = _loaded
                st.success(f"Loaded run {_sel_entry.get('run_id', '?')}")
                st.rerun()

        # --- Compare two runs ---
        if len(_all_hist) >= 2:
            st.markdown("---")
            st.subheader("Compare two runs")
            _cmp_ids = [e.get("run_id", "?") for e in _all_hist]
            _ca_col, _cb_col = st.columns(2)
            with _ca_col:
                _cmp_a_idx = st.selectbox("Run A", options=list(range(len(_cmp_ids))),
                                          format_func=lambda i: _cmp_ids[i],
                                          index=min(1, len(_cmp_ids) - 1), key="sb_cmp_a")
            with _cb_col:
                _cmp_b_idx = st.selectbox("Run B", options=list(range(len(_cmp_ids))),
                                          format_func=lambda i: _cmp_ids[i],
                                          index=0, key="sb_cmp_b")
            _ea = _all_hist[_cmp_a_idx]
            _eb = _all_hist[_cmp_b_idx]

            def _avg_occ(e: dict) -> str:  # type: ignore[type-arg]
                """Extract avg_occupancy from embedded headcount_summary JSON."""
                import json as _json
                raw = e.get("headcount_summary_json", "")
                if raw:
                    try:
                        hc = _json.loads(raw)
                        v = hc.get("avg_occupancy", "N/A")
                        return str(v) if v is not None else "N/A"
                    except Exception:
                        pass
                return "N/A"

            st.markdown("| Metric | Run A | Run B |")
            st.markdown("|--------|-------|-------|")
            for _mk, _ml in [("peak_occupancy", "Peak occ."),
                             ("time_to_peak", "Time to peak"),
                             ("peak_state", "Peak state"),
                             ("headcount_now", "Headcount now"),
                             ("forecast_next", "Forecast next"),
                             ("prediction_method", "Prediction method")]:
                st.markdown(f"| {_ml} | {_ea.get(_mk, 'N/A')} | {_eb.get(_mk, 'N/A')} |")
            # Avg occupancy from embedded headcount summary
            st.markdown(f"| Avg occupancy | {_avg_occ(_ea)} | {_avg_occ(_eb)} |")

        # --- Cleanup ---
        st.markdown("---")
        st.subheader("🧹 Cleanup")
        if _all_hist:
            _del_idx = st.selectbox(
                "Select run to delete",
                options=list(range(len(_all_hist))),
                format_func=lambda i: _all_hist[i].get("run_id", "?"),
                key="hist_del_idx",
            )
            _also_del_outputs = st.checkbox("Also delete output files on disk", value=False, key="del_also_outputs")
            if st.button("🗑 Delete selected run", key="hist_del_btn"):
                _del_rid = _all_hist[_del_idx].get("run_id", "")
                _d_ok, _d_msg = delete_history_entry(REPO_ROOT, _del_rid, also_delete_outputs=_also_del_outputs)
                if _d_ok:
                    st.success(_d_msg)
                    st.session_state["run_history"] = read_history_index(REPO_ROOT)
                    st.rerun()
                else:
                    st.error(_d_msg)

            st.markdown("---")
            _keep_n = int(st.number_input("Keep last N runs", min_value=1, max_value=10, value=3, step=1, key="prune_n"))
            _prune_del_outputs = st.checkbox("Also delete pruned output dirs", value=False, key="prune_del_out")
            if st.button("Keep last N, delete older", key="prune_btn"):
                _p_count, _p_msgs = prune_history(REPO_ROOT, keep=_keep_n, also_delete_outputs=_prune_del_outputs)
                if _p_count > 0:
                    st.success(f"Pruned {_p_count} run(s).")
                    for _pm in _p_msgs:
                        st.caption(_pm)
                    st.session_state["run_history"] = read_history_index(REPO_ROOT)
                    st.rerun()
                else:
                    st.info("Nothing to prune.")

all_configs = discover_configs(REPO_ROOT)
if not all_configs:
    st.error("No configs found under configs/*.yaml")
    st.stop()

config_options = [p.relative_to(REPO_ROOT).as_posix() for p in all_configs]
default_idx = config_options.index("configs/demo_voa_queue.yaml") if "configs/demo_voa_queue.yaml" in config_options else 0

selected_config_rel = st.selectbox("Select config", options=config_options, index=default_idx)
selected_config = REPO_ROOT / selected_config_rel

summary = config_runtime_summary(selected_config)
st.markdown("### Selected config quick check")
st.write(f"- Config: {selected_config_rel}")
st.write(f"- video_id: {summary['video_id']}")
st.write(f"- input_video_path: {sanitise_display_path(summary['input_video_path'], REPO_ROOT)}")
if summary["input_exists"] == "yes":
    st.success("Input video exists ✅")
else:
    st.warning("Input video not found yet ⚠️. Put file under data/raw_videos/ or switch to demo config.")
st.write(f"- output_dir: {sanitise_display_path(summary['output_dir'], REPO_ROOT)}")

preview_seconds = int(st.number_input("Preview max seconds", min_value=1, max_value=120, value=10, step=1))

col_a, col_b = st.columns(2)
with col_a:
    if st.button("Run PRD core flow (1→5)"):
        core = ["sanity", "first_frame", "qc", "preview", "run_all"]
        all_logs: list[str] = []
        for step_key in core:
            cmd = build_command(
                step_key=step_key,
                python_executable=_python_executable(),
                repo_root=REPO_ROOT,
                config_path=selected_config,
                preview_seconds=preview_seconds,
            )
            rc, output = _run_command(cmd, REPO_ROOT)
            all_logs.append(f"$ {command_to_shell(cmd)}\n[exit={rc}]\n{output}\n")
            if rc != 0:
                st.error(f"Stopped at step '{step_key}' (exit {rc}).")
                st.text_area("Core flow log", value="\n".join(all_logs), height=320)
                break
        else:
            st.success("Core flow completed successfully.")
            st.text_area("Core flow log", value="\n".join(all_logs), height=320)

with col_b:
    if st.button("Run packaging flow (6→8)"):
        pack = ["writeup", "appendix", "local_release_assets"]
        all_logs: list[str] = []
        for step_key in pack:
            cmd = build_command(
                step_key=step_key,
                python_executable=_python_executable(),
                repo_root=REPO_ROOT,
                config_path=selected_config,
                preview_seconds=preview_seconds,
            )
            rc, output = _run_command(cmd, REPO_ROOT)
            all_logs.append(f"$ {command_to_shell(cmd)}\n[exit={rc}]\n{output}\n")
            if rc != 0:
                st.error(f"Stopped at step '{step_key}' (exit {rc}).")
                st.text_area("Packaging flow log", value="\n".join(all_logs), height=320)
                break
        else:
            st.success("Packaging flow completed successfully.")
            st.text_area("Packaging flow log", value="\n".join(all_logs), height=320)

st.divider()
for step in prd_steps():
    with st.expander(step.title, expanded=False):
        _render_step(
            step_key=step.key,
            title=step.title,
            description=step.description,
            config_path=selected_config if step.needs_config else None,
            preview_seconds=preview_seconds,
        )

st.divider()
st.subheader("Where to find outputs")
st.write("- Core pipeline outputs: in each config's output_dir")
st.write("- Thesis snippets: docs/thesis/")
st.write("- Appendix pack: data/processed/thesis_appendix_pack/")
st.write("- Local release assets: data/processed/release_assets_tmp/")
st.write("- Nothing is auto-published by this UI; all outputs remain local unless you share them manually.")

st.warning(
    "Privacy reminder: do not publish raw videos/private manifests. "
    "Use derived outputs only for sharing."
)

st.divider()
st.subheader("Run history timeline (on-location)")
history_limit = int(st.number_input("History rows", min_value=1, max_value=50, value=10, step=1, key="history_limit"))
all_history = list_on_location_runs(REPO_ROOT, limit=history_limit)

col_f1, col_f2, col_f3 = st.columns(3)
with col_f1:
    video_kw = st.text_input("Filter video_id contains", value="", key="hist_video_kw")
with col_f2:
    start_s = st.text_input("Start date (YYYYMMDD, optional)", value="", key="hist_start")
with col_f3:
    end_s = st.text_input("End date (YYYYMMDD, optional)", value="", key="hist_end")


def _parse_yyyymmdd(s: str):
    v = s.strip()
    if not v:
        return None
    try:
        return datetime.strptime(v, "%Y%m%d").date()
    except Exception:
        return None


start_d = _parse_yyyymmdd(start_s)
end_d = _parse_yyyymmdd(end_s)

history = filter_run_summaries(
    all_history,
    video_id_contains=video_kw,
    start_date=start_d,
    end_date=end_d,
)

if not history:
    st.info("No on-location runs found yet.")
else:
    history_rows = [
        {
            "run_id": r.run_id,
            "video_id": r.video_id,
            "headcount_now": r.headcount_now,
            "forecast_next": r.forecast_next,
            "forecast_busy": r.forecast_busy,
            "forecast_relief": r.forecast_relief,
            "output_dir": sanitise_display_path(r.output_dir, REPO_ROOT),
        }
        for r in history
    ]
    st.dataframe(history_rows, use_container_width=True)
    history_csv = run_summaries_to_csv(history)
    _download_fragment(
        "Download filtered history CSV",
        data=history_csv.encode("utf-8"),
        file_name="on_location_run_history.csv",
        mime="text/csv",
        key="dl_hist_csv",
    )

    run_ids = [r.run_id for r in history]
    if len(run_ids) >= 2:
        c_a, c_b = st.columns(2)
        with c_a:
            run_a = st.selectbox("Compare run A", options=run_ids, index=1, key="cmp_a")
        with c_b:
            run_b = st.selectbox("Compare run B", options=run_ids, index=0, key="cmp_b")

        a_obj = next(r for r in history if r.run_id == run_a)
        b_obj = next(r for r in history if r.run_id == run_b)
        cmp = compare_run_summaries(a_obj, b_obj)

        st.markdown("### Quick compare")
        st.write(f"- Run A: {cmp['run_a']}")
        st.write(f"- Run B: {cmp['run_b']}")
        st.write(f"- Δ headcount_now (B-A): {cmp['headcount_delta']}")
        st.write(f"- Δ forecast_next (B-A): {cmp['forecast_next_delta']}")
        st.write(f"- Δ forecast_busy (B-A): {cmp['forecast_busy_delta']}")
        st.write(f"- Δ forecast_relief (B-A): {cmp['forecast_relief_delta']}")
