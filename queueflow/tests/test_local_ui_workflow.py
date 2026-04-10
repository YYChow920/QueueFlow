from __future__ import annotations

from pathlib import Path

from scripts.ui_workflow_files import (
    build_last_run_payload,
    build_outputs_zip,
    build_command,
    create_runtime_config_from_template,
    discover_preview_video,
    final_demo_run_readiness,
    parse_forecast_table,
    persist_uploaded_video,
    resolve_final_demo_run_config,
    summarize_outcomes,
    upload_size_guard,
)
from scripts.ui_metrics import build_forecast_summary, queue_state_badge


_MINIMAL_TEMPLATE_TEXT = (
    "input_video_path: data/raw_videos/mobile_cam1.webm\n"
    "output_dir: data/processed/mobile_cam1\n"
    "roi_polygon: [[0,0],[1,0],[1,1],[0,1]]\n"
    "entry_line: [[0,0],[1,0]]\n"
    "exit_line: [[0,1],[1,1]]\n"
    "frame_sample_fps: 5\n"
    "window_seconds: 2\n"
)


def _write_minimal_template(repo: Path, name: str = "mobile_cam1.yaml") -> Path:
    template = repo / "configs" / name
    template.parent.mkdir(parents=True, exist_ok=True)
    template.write_text(_MINIMAL_TEMPLATE_TEXT, encoding="utf-8")
    return template


def test_build_preview_command_includes_max_seconds(tmp_path: Path) -> None:
    cfg = tmp_path / "configs/demo.yaml"
    cfg.parent.mkdir(parents=True, exist_ok=True)
    cfg.write_text("video_id: demo\n", encoding="utf-8")

    cmd = build_command(
        step_key="preview",
        python_executable="python",
        repo_root=tmp_path,
        config_path=cfg,
        preview_seconds=12,
    )

    assert cmd[-2:] == ["--max-seconds", "12"]
    joined = " ".join(cmd)
    assert "review preview" in joined
    assert "2.app_core.py" in joined or "src.app_core" in joined or "-m app_core" in joined


def test_upload_and_runtime_config_generation(tmp_path: Path) -> None:
    repo = tmp_path / "queueflow"
    template = _write_minimal_template(repo)

    saved, _ = persist_uploaded_video(repo, filename="my clip.mp4", content=b"123")
    cfg = create_runtime_config_from_template(
        repo,
        template_config=template,
        uploaded_video_path=saved,
        run_id="R1",
    )

    assert saved.exists()
    assert cfg.exists()
    assert cfg.relative_to(repo).as_posix().startswith("configs/runtime_uploads/")
    text = cfg.read_text(encoding="utf-8")
    # Persisted uploads now live under runtime_uploads/<YYYYMMDD>/<uuid>/
    assert "runtime_uploads/" in text
    assert "my_clip.mp4" in text
    assert "video_id: my_clip" in text
    assert "data/processed/on_location_R1" in text


def test_resolve_final_demo_run_config_rejects_template_path(tmp_path: Path) -> None:
    repo = tmp_path / "queueflow"
    template = _write_minimal_template(repo)

    try:
        resolve_final_demo_run_config(template, template)
    except ValueError as exc:
        assert "generated runtime config" in str(exc)
    else:
        raise AssertionError("Expected template path to be rejected for final demo run config")


def test_final_demo_run_readiness_blocks_missing_upload_and_accepts_runtime(tmp_path: Path) -> None:
    ready, msg = final_demo_run_readiness(None, None)
    assert ready is False
    assert "Upload a video first" in msg

    repo = tmp_path / "queueflow"
    template = _write_minimal_template(repo)
    saved, _ = persist_uploaded_video(repo, filename="clip.mp4", content=b"123")
    runtime_cfg = create_runtime_config_from_template(
        repo,
        template_config=template,
        uploaded_video_path=saved,
        run_id="R3",
    )

    ready2, msg2 = final_demo_run_readiness(saved, runtime_cfg)
    assert ready2 is True
    assert msg2 == "Ready to run."


def test_main_ui_no_longer_shows_advanced_manual_tools() -> None:
    ui_script = Path(__file__).resolve().parents[1] / "scripts/local_ui.py"
    text = ui_script.read_text(encoding="utf-8")
    assert "Advanced manual tools (optional)" not in text
    assert "Active runtime config" not in text
    assert "Using runtime config:" not in text
    assert "Uploaded video:" not in text
    assert "Runtime config points to the uploaded video" not in text


def test_summarize_outcomes_reads_metrics_and_forecast(tmp_path: Path) -> None:
    repo = tmp_path / "queueflow"
    cfg = repo / "configs/runtime_uploads/on_location_X.yaml"
    out_dir = repo / "data/processed/on_location_X"
    cfg.parent.mkdir(parents=True, exist_ok=True)
    out_dir.mkdir(parents=True, exist_ok=True)

    cfg.write_text(
        "input_video_path: data/raw_videos/a.mp4\n"
        "output_dir: data/processed/on_location_X\n"
        "roi_polygon: [[0,0],[1,0],[1,1],[0,1]]\n"
        "entry_line: [[0,0],[1,0]]\n"
        "exit_line: [[0,1],[1,1]]\n"
        "frame_sample_fps: 5\n"
        "window_seconds: 2\n",
        encoding="utf-8",
    )

    (out_dir / "metrics_demo.csv").write_text(
        "timestamp_start,timestamp_end,occupancy\n0,2,3\n2,4,7\n",
        encoding="utf-8",
    )
    (out_dir / "forecast_demo.csv").write_text(
        "horizon_step,occupancy_pred,occupancy_pred_busy,occupancy_pred_relief\n1,8,10,6\n",
        encoding="utf-8",
    )
    (out_dir / "report_demo.md").write_text("# report\n", encoding="utf-8")
    (out_dir / "preview_demo.mp4").write_bytes(b"mp4")

    s = summarize_outcomes(cfg)
    assert s["headcount_now"] == "7.00"
    assert s["forecast_next"] == "8.00"
    assert s["forecast_busy"] == "10.00"
    assert s["forecast_relief"] == "6.00"
    assert s["preview_mp4"].endswith("preview_demo.mp4")




def test_discover_preview_video_picks_solutions_and_newest(tmp_path: Path) -> None:
    out = tmp_path / "output"
    out.mkdir()
    # Create two preview files
    old = out / "preview_demo.mp4"
    old.write_bytes(b"old")
    solutions = out / "preview_solutions_demo.mp4"
    solutions.write_bytes(b"solutions")

    # Without prefer_solutions: should still find a file (newest by mtime)
    result = discover_preview_video(out, prefer_solutions=False)
    assert result.path is not None
    assert result.path.is_absolute()
    assert result.mime == "video/mp4"
    assert result.filename.endswith(".mp4")

    # With prefer_solutions: should pick the solutions variant
    result_sol = discover_preview_video(out, prefer_solutions=True)
    assert result_sol.path is not None
    assert "solutions" in result_sol.filename

    # Empty dir -> reason returned
    empty = tmp_path / "empty_output"
    empty.mkdir()
    result_empty = discover_preview_video(empty)
    assert result_empty.path is None
    assert "Preview not generated" in result_empty.reason

    # Non-existent dir
    result_missing = discover_preview_video(tmp_path / "no_such_dir")
    assert result_missing.path is None
    assert "does not exist" in result_missing.reason


def test_build_last_run_payload_is_serialisable() -> None:
    payload = build_last_run_payload(
        output_dir="/tmp/out",
        preview_path="/tmp/out/preview_demo.mp4",
        preview_mime="video/mp4",
        outputs_manifest=[{"name": "metrics.csv", "size": "1.2 KB"}],
        headcount_now="5.00",
        forecast_next="6.00",
        forecast_busy="8.00",
        forecast_relief="3.00",
        metrics_csv="/tmp/out/metrics.csv",
        forecast_csv="/tmp/out/forecast.csv",
        report_md="/tmp/out/report.md",
        preview_mp4="/tmp/out/preview_demo.mp4",
        config_path="/tmp/cfg.yaml",
        run_id="20260217_120000",
    )
    # Must be JSON-serialisable (survives st.session_state)
    import json
    text = json.dumps(payload)
    loaded = json.loads(text)
    assert loaded["output_dir"] == "/tmp/out"
    assert loaded["headcount_now"] == "5.00"
    assert loaded["run_id"] == "20260217_120000"
    assert loaded["preview_path"] == "/tmp/out/preview_demo.mp4"
    assert "timestamp" in loaded
    # Calling twice yields independent dicts (no shared state)
    payload2 = build_last_run_payload(
        output_dir="/x", preview_path="", preview_mime="",
        outputs_manifest=[], headcount_now="0", forecast_next="0",
        forecast_busy="0", forecast_relief="0", metrics_csv="",
        forecast_csv="", report_md="", preview_mp4="",
        config_path="", run_id="R2",
    )
    assert payload2["run_id"] == "R2"
    assert payload["run_id"] == "20260217_120000"  # unchanged


def test_build_outputs_zip_includes_derived_only(tmp_path: Path) -> None:
    out = tmp_path / "output"
    out.mkdir()
    # Derived outputs
    (out / "metrics_demo.csv").write_text("a,b\n1,2\n", encoding="utf-8")
    (out / "forecast_demo.csv").write_text("h,p\n1,5\n", encoding="utf-8")
    (out / "report_demo.md").write_text("# report\n", encoding="utf-8")
    (out / "preview_demo.mp4").write_bytes(b"mp4fake")
    (out / "recommendations_demo.json").write_text("{}", encoding="utf-8")
    # QC subdir
    qc = out / "qc"
    qc.mkdir()
    (qc / "video_qc_demo.json").write_text("{}", encoding="utf-8")
    # Non-matching file (should be excluded)
    (out / "raw_upload.mov").write_bytes(b"rawvideo")

    import zipfile
    zip_path = build_outputs_zip(out)
    assert zip_path is not None
    assert zip_path.exists()
    assert zip_path.name == "outputs_bundle.zip"

    with zipfile.ZipFile(zip_path, "r") as zf:
        names = zf.namelist()
    assert "metrics_demo.csv" in names
    assert "forecast_demo.csv" in names
    assert "report_demo.md" in names
    assert "preview_demo.mp4" in names
    assert "recommendations_demo.json" in names
    assert "qc/video_qc_demo.json" in names
    # Raw video should NOT be included
    assert "raw_upload.mov" not in names

    # Empty dir -> None
    empty = tmp_path / "empty"
    empty.mkdir()
    assert build_outputs_zip(empty) is None

    # Non-existent dir -> None
    assert build_outputs_zip(tmp_path / "nope") is None


# ---------------------------------------------------------------------------
# P16.12 — Forecast panel helpers
# ---------------------------------------------------------------------------


def test_parse_forecast_table_reads_rows(tmp_path: Path) -> None:
    fc = tmp_path / "forecast_demo.csv"
    fc.write_text(
        "horizon_step,occupancy_pred,occupancy_pred_busy,occupancy_pred_relief\n"
        "1,8,10,6\n"
        "2,12,15,9\n"
        "3,20,25,14\n",
        encoding="utf-8",
    )
    rows = parse_forecast_table(fc)
    assert len(rows) == 3
    assert rows[0]["horizon_step"] == "1"
    assert rows[0]["occupancy_pred"] == "8"
    assert rows[2]["occupancy_pred"] == "20"

    # Non-existent file
    assert parse_forecast_table(tmp_path / "no_such.csv") == []


def test_parse_forecast_table_handles_missing_columns(tmp_path: Path) -> None:
    """CSV with only horizon_step (no busy/relief cols) should still parse."""
    fc = tmp_path / "forecast_minimal.csv"
    fc.write_text(
        "horizon_step,occupancy_pred\n"
        "1,8\n"
        "2,12\n",
        encoding="utf-8",
    )
    rows = parse_forecast_table(fc)
    assert len(rows) == 2
    assert "occupancy_pred_busy" not in rows[0]
    assert rows[1]["occupancy_pred"] == "12"


def test_parse_forecast_table_handles_malformed_rows(tmp_path: Path) -> None:
    """Extra commas / empty trailing fields should not crash the parser."""
    fc = tmp_path / "forecast_messy.csv"
    fc.write_text(
        "horizon_step,occupancy_pred,extra\n"
        "1,8,\n"
        "2,,note\n"
        "3,20,ok\n",
        encoding="utf-8",
    )
    rows = parse_forecast_table(fc)
    assert len(rows) == 3
    # Row with empty occupancy_pred should still exist (empty string)
    assert rows[1]["occupancy_pred"] == ""


def test_build_forecast_summary_extracts_peak_and_state() -> None:
    rows = [
        {"horizon_step": "1", "occupancy_pred": "3"},
        {"horizon_step": "2", "occupancy_pred": "18"},
        {"horizon_step": "3", "occupancy_pred": "12"},
    ]
    # Default step_seconds = 900 (15 min) when nothing else provided
    summary = build_forecast_summary(rows)
    assert summary["peak_occupancy"] == "18.00"
    assert summary["peak_step"] == "2"
    assert summary["time_to_peak"] == "30 min"  # 2 × 900s = 1800s = 30 min
    assert summary["current_state"] == "Low"
    assert summary["peak_state"] == "High"
    assert summary["num_steps"] == "3"
    assert summary["step_seconds"] == "900"
    assert summary["step_seconds_source"] == "assumed"

    # Empty rows
    empty = build_forecast_summary([])
    assert empty["peak_occupancy"] == "N/A"
    assert empty["num_steps"] == "0"
    assert empty["step_seconds_source"] == "assumed"


def test_build_forecast_summary_with_explicit_step_seconds() -> None:
    rows = [
        {"horizon_step": "1", "occupancy_pred": "3"},
        {"horizon_step": "2", "occupancy_pred": "18"},
        {"horizon_step": "3", "occupancy_pred": "12"},
    ]
    summary = build_forecast_summary(rows, step_seconds=60)
    assert summary["time_to_peak"] == "2 min"  # 2 × 60s = 120s = 2 min
    assert summary["step_seconds"] == "60"
    assert summary["step_seconds_source"] == "config"


def test_build_forecast_summary_with_bin_seconds_alias() -> None:
    rows = [
        {"horizon_step": "1", "occupancy_pred": "10"},
        {"horizon_step": "4", "occupancy_pred": "25"},
    ]
    summary = build_forecast_summary(rows, bin_seconds=120)
    assert summary["time_to_peak"] == "8 min"  # 4 × 120s = 480s = 8 min
    assert summary["step_seconds"] == "120"
    assert summary["step_seconds_source"] == "config"


def test_build_forecast_summary_autodetects_from_csv_column() -> None:
    rows = [
        {"horizon_step": "1", "occupancy_pred": "5", "bin_seconds": "30"},
        {"horizon_step": "2", "occupancy_pred": "10", "bin_seconds": "30"},
    ]
    summary = build_forecast_summary(rows)
    assert summary["time_to_peak"] == "1 min"  # 2 × 30s = 60s = 1 min
    assert summary["step_seconds"] == "30"
    assert summary["step_seconds_source"] == "csv"


def test_build_forecast_summary_config_overrides_csv_column() -> None:
    rows = [
        {"horizon_step": "1", "occupancy_pred": "5", "bin_seconds": "30"},
        {"horizon_step": "2", "occupancy_pred": "10", "bin_seconds": "30"},
    ]
    summary = build_forecast_summary(rows, step_seconds=600)
    # Config value should take priority over CSV column
    assert summary["step_seconds"] == "600"
    assert summary["step_seconds_source"] == "config"


def test_queue_state_badge_all_ranges() -> None:
    assert queue_state_badge(0) == "Low"
    assert queue_state_badge(4.9) == "Low"
    assert queue_state_badge(5.0) == "Moderate"
    assert queue_state_badge(14.9) == "Moderate"
    assert queue_state_badge(15.0) == "High"
    assert queue_state_badge(29.9) == "High"
    assert queue_state_badge(30.0) == "Critical"
    assert queue_state_badge(100) == "Critical"
    assert queue_state_badge(float("inf")) == "N/A"


def test_last_run_payload_includes_forecast_keys() -> None:
    rows = [{"horizon_step": "1", "occupancy_pred": "5"}]
    summary = {"peak_occupancy": "5.00", "peak_step": "1"}
    payload = build_last_run_payload(
        output_dir="/tmp/out",
        preview_path="",
        preview_mime="",
        outputs_manifest=[],
        headcount_now="5.00",
        forecast_next="5.00",
        forecast_busy="7.00",
        forecast_relief="3.00",
        metrics_csv="/tmp/out/metrics.csv",
        forecast_csv="/tmp/out/forecast.csv",
        report_md="/tmp/out/report.md",
        preview_mp4="",
        config_path="/tmp/cfg.yaml",
        run_id="20260217_130000",
        forecast_rows=rows,
        forecast_summary=summary,
    )
    import json
    text = json.dumps(payload)
    loaded = json.loads(text)
    assert loaded["forecast_rows"] == rows
    assert loaded["forecast_summary"] == summary

    # Without forecast args: defaults to empty
    payload2 = build_last_run_payload(
        output_dir="/x", preview_path="", preview_mime="",
        outputs_manifest=[], headcount_now="0", forecast_next="0",
        forecast_busy="0", forecast_relief="0", metrics_csv="",
        forecast_csv="", report_md="", preview_mp4="",
        config_path="", run_id="R2",
    )
    assert payload2["forecast_rows"] == []
    assert payload2["forecast_summary"] == {}


# ---------------------------------------------------------------------------
# P16.14 — Upload persistence + size guardrails
# ---------------------------------------------------------------------------


def test_persist_upload_writes_file_and_returns_abs_path(tmp_path: Path) -> None:
    repo = tmp_path / "queueflow"
    repo.mkdir()
    content = b"fake video content 12345"
    abs_path, meta = persist_uploaded_video(
        repo, filename="My Clip.mp4", content=content,
    )
    assert abs_path.exists()
    assert abs_path.is_absolute()
    assert abs_path.read_bytes() == content
    # Path should be under runtime_uploads/<YYYYMMDD>/<uuid>/
    rel = abs_path.relative_to(repo)
    parts = rel.parts
    assert parts[0] == "data"
    assert parts[1] == "raw_videos"
    assert parts[2] == "runtime_uploads"
    # parts[3] should be YYYYMMDD (8 digits)
    assert len(parts[3]) == 8 and parts[3].isdigit()
    # parts[4] should be a uuid4 (36 chars with hyphens)
    assert len(parts[4]) == 36 and "-" in parts[4]
    # meta
    assert meta["name"] == "My Clip.mp4"
    assert meta["size_bytes"] == len(content)
    assert meta["ext"] == ".mp4"
    # JSON-serialisable
    import json
    json.dumps(meta)


def test_persist_upload_preserves_extension(tmp_path: Path) -> None:
    repo = tmp_path / "queueflow"
    repo.mkdir()
    abs_path, meta = persist_uploaded_video(
        repo, filename="vid.webm", content=b"webm",
    )
    assert abs_path.suffix == ".webm"
    assert meta["ext"] == ".webm"


def test_size_guard_allows_small_file() -> None:
    ok, msg = upload_size_guard(1024)
    assert ok is True
    assert msg == ""


def test_size_guard_blocks_large_upload() -> None:
    big = 300 * 1024 * 1024  # 300 MB
    ok, msg = upload_size_guard(big)
    assert ok is False
    assert "too large" in msg.lower()
    assert "200 MB" in msg
    assert "Local file path" in msg


def test_size_guard_custom_limit() -> None:
    ok, msg = upload_size_guard(50, limit_bytes=40)
    assert ok is False
    ok2, msg2 = upload_size_guard(30, limit_bytes=40)
    assert ok2 is True


def test_persist_upload_session_payload_serialisable(tmp_path: Path) -> None:
    """Verify that persisted upload meta is JSON-serialisable for st.session_state."""
    repo = tmp_path / "queueflow"
    repo.mkdir()
    abs_path, meta = persist_uploaded_video(
        repo, filename="test.mov", content=b"mov content",
    )
    payload = {
        "uploaded_video_path": str(abs_path),
        "uploaded_video_meta": meta,
    }
    import json
    text = json.dumps(payload)
    loaded = json.loads(text)
    assert loaded["uploaded_video_path"] == str(abs_path)
    assert loaded["uploaded_video_meta"]["name"] == "test.mov"
