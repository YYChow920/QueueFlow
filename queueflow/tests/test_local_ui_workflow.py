from __future__ import annotations

from datetime import date
from pathlib import Path

from src.ui.workflow import (
    build_forecast_summary,
    build_last_run_payload,
    build_outputs_manifest,
    build_outputs_zip,
    build_report_card,
    cleanup_runtime_upload,
    compare_run_summaries,
    build_command,
    command_to_shell,
    config_runtime_summary,
    create_runtime_config_from_template,
    discover_configs,
    discover_preview_video,
    filter_run_summaries,
    format_preview_download_meta,
    list_on_location_runs,
    onboarding_checklist,
    open_folder_command,
    parse_forecast_table,
    persist_uploaded_video,
    queue_state_badge,
    run_summaries_to_csv,
    runtime_uploads_disk_usage,
    save_uploaded_video,
    summarize_packaging_outputs,
    summarize_outcomes,
    step_guide,
    upload_size_guard,
    validate_local_video_path,
)


def test_discover_configs_sorted(tmp_path: Path) -> None:
    cfg_dir = tmp_path / "configs"
    cfg_dir.mkdir(parents=True, exist_ok=True)
    (cfg_dir / "b.yaml").write_text("a: 1\n", encoding="utf-8")
    (cfg_dir / "a.yaml").write_text("a: 1\n", encoding="utf-8")

    found = discover_configs(tmp_path)
    assert [p.name for p in found] == ["a.yaml", "b.yaml"]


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
    assert "03_preview_overlay.py" in " ".join(cmd)


def test_build_local_release_assets_command_has_stable_names(tmp_path: Path) -> None:
    cmd = build_command(
        step_key="local_release_assets",
        python_executable="python",
        repo_root=tmp_path,
        config_path=None,
    )
    shell = command_to_shell(cmd)
    assert "appendix_pack.zip" in shell
    assert "thesis_results.zip" in shell
    assert "outputs.env" in shell


def test_onboarding_checklist_has_upload_guidance() -> None:
    items = onboarding_checklist()
    assert any("data/raw_videos" in x for x in items)
    assert any("demo" in x.lower() for x in items)


def test_config_runtime_summary_marks_missing_input(tmp_path: Path) -> None:
    cfg = tmp_path / "queueflow/configs/my.yaml"
    cfg.parent.mkdir(parents=True, exist_ok=True)
    cfg.write_text(
        "video_id: my_video\ninput_video_path: data/raw_videos/not_found.mp4\noutput_dir: data/processed/my_out\n",
        encoding="utf-8",
    )

    summary = config_runtime_summary(cfg)
    assert summary["video_id"] == "my_video"
    assert summary["input_exists"] == "no"
    assert summary["output_dir"] == "data/processed/my_out"


def test_step_guide_contains_what_happens() -> None:
    guide = step_guide("run_all")
    assert guide.what_happens
    assert any("vision" in x.lower() for x in guide.what_happens)


def test_upload_and_runtime_config_generation(tmp_path: Path) -> None:
    repo = tmp_path / "queueflow"
    (repo / "configs").mkdir(parents=True, exist_ok=True)
    template = repo / "configs/mobile_cam1.yaml"
    template.write_text(
        "input_video_path: data/raw_videos/mobile_cam1.webm\n"
        "output_dir: data/processed/mobile_cam1\n"
        "roi_polygon: [[0,0],[1,0],[1,1],[0,1]]\n"
        "entry_line: [[0,0],[1,0]]\n"
        "exit_line: [[0,1],[1,1]]\n"
        "frame_sample_fps: 5\n"
        "window_seconds: 2\n",
        encoding="utf-8",
    )

    saved = save_uploaded_video(repo, filename="my clip.mp4", content=b"123", run_id="R1")
    cfg = create_runtime_config_from_template(
        repo,
        template_config=template,
        uploaded_video_path=saved,
        run_id="R1",
    )

    assert saved.exists()
    assert cfg.exists()
    text = cfg.read_text(encoding="utf-8")
    # P16.14: save_uploaded_video now persists under runtime_uploads/<YYYYMMDD>/<uuid>/
    assert "runtime_uploads/" in text
    assert "my_clip.mp4" in text
    assert "data/processed/on_location_R1" in text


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


def test_summarize_packaging_outputs(tmp_path: Path) -> None:
    repo = tmp_path / "queueflow"
    (repo / "docs/thesis").mkdir(parents=True, exist_ok=True)
    (repo / "docs/thesis/evaluation.md").write_text("# eval\n", encoding="utf-8")

    app_root = repo / "data/processed/thesis_appendix_pack"
    app_root.mkdir(parents=True, exist_ok=True)
    (app_root / "20260101_000000").mkdir(parents=True, exist_ok=True)
    (app_root / "20260101_000000.zip").write_bytes(b"zip")

    rel = repo / "data/processed/release_assets_tmp"
    rel.mkdir(parents=True, exist_ok=True)
    (rel / "appendix_pack.zip").write_bytes(b"a")
    (rel / "thesis_results.zip").write_bytes(b"b")
    (rel / "outputs.env").write_text("x=y\n", encoding="utf-8")

    s = summarize_packaging_outputs(repo)
    assert s["evaluation_md"].endswith("docs/thesis/evaluation.md")
    assert s["appendix_zip_latest"].endswith("20260101_000000.zip")
    assert s["appendix_zip_stable"].endswith("release_assets_tmp/appendix_pack.zip")
    assert s["thesis_results_zip_stable"].endswith("release_assets_tmp/thesis_results.zip")


def test_build_report_card_contains_core_fields(tmp_path: Path) -> None:
    repo = tmp_path / "queueflow"
    cfg = repo / "configs/runtime_uploads/on_location_X.yaml"
    out_dir = repo / "data/processed/on_location_X"
    cfg.parent.mkdir(parents=True, exist_ok=True)
    out_dir.mkdir(parents=True, exist_ok=True)

    cfg.write_text(
        "video_id: demo\n"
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
        "timestamp_start,timestamp_end,occupancy\n0,2,4\n",
        encoding="utf-8",
    )
    (out_dir / "forecast_demo.csv").write_text(
        "horizon_step,occupancy_pred,occupancy_pred_busy,occupancy_pred_relief\n1,5,6,3\n",
        encoding="utf-8",
    )
    (out_dir / "report_demo.md").write_text("# report\n", encoding="utf-8")

    card = build_report_card(cfg, include_packaging=False)
    assert "QueueFlow Latest Run Report Card" in card.markdown
    assert "Headcount now: 4.00" in card.markdown
    assert '"headcount_now": "4.00"' in card.json_text


def test_list_on_location_runs_and_compare(tmp_path: Path) -> None:
    repo = tmp_path / "queueflow"
    run_a = repo / "data/processed/on_location_A"
    run_b = repo / "data/processed/on_location_B"
    run_a.mkdir(parents=True, exist_ok=True)
    run_b.mkdir(parents=True, exist_ok=True)

    (run_a / "metrics_demo.csv").write_text("timestamp_start,timestamp_end,occupancy\n0,1,2\n", encoding="utf-8")
    (run_a / "forecast_demo.csv").write_text(
        "horizon_step,occupancy_pred,occupancy_pred_busy,occupancy_pred_relief\n1,3,4,2\n",
        encoding="utf-8",
    )
    (run_b / "metrics_demo.csv").write_text("timestamp_start,timestamp_end,occupancy\n0,1,5\n", encoding="utf-8")
    (run_b / "forecast_demo.csv").write_text(
        "horizon_step,occupancy_pred,occupancy_pred_busy,occupancy_pred_relief\n1,7,9,4\n",
        encoding="utf-8",
    )

    runs = list_on_location_runs(repo, limit=10)
    assert len(runs) == 2

    a = next(r for r in runs if r.run_id == "A")
    b = next(r for r in runs if r.run_id == "B")
    cmp = compare_run_summaries(a, b)
    assert cmp["headcount_delta"] in {"+3.00", "-3.00"}
    assert cmp["forecast_next_delta"] in {"+4.00", "-4.00"}


def test_filter_and_csv_export_history(tmp_path: Path) -> None:
    repo = tmp_path / "queueflow"
    run1 = repo / "data/processed/on_location_20260215_120000"
    run2 = repo / "data/processed/on_location_20260216_120000"
    run1.mkdir(parents=True, exist_ok=True)
    run2.mkdir(parents=True, exist_ok=True)

    (run1 / "metrics_alpha.csv").write_text("timestamp_start,timestamp_end,occupancy\n0,1,2\n", encoding="utf-8")
    (run1 / "forecast_alpha.csv").write_text(
        "horizon_step,occupancy_pred,occupancy_pred_busy,occupancy_pred_relief\n1,3,4,2\n",
        encoding="utf-8",
    )
    (run2 / "metrics_beta.csv").write_text("timestamp_start,timestamp_end,occupancy\n0,1,5\n", encoding="utf-8")
    (run2 / "forecast_beta.csv").write_text(
        "horizon_step,occupancy_pred,occupancy_pred_busy,occupancy_pred_relief\n1,7,9,4\n",
        encoding="utf-8",
    )

    runs = list_on_location_runs(repo, limit=10)
    filtered = filter_run_summaries(
        runs,
        video_id_contains="beta",
        start_date=date(2026, 2, 16),
        end_date=date(2026, 2, 16),
    )
    assert len(filtered) == 1
    assert filtered[0].video_id == "beta"

    csv_text = run_summaries_to_csv(filtered)
    assert "run_id,video_id,headcount_now" in csv_text
    assert "beta" in csv_text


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


def test_build_outputs_manifest_lists_files(tmp_path: Path) -> None:
    out = tmp_path / "output"
    out.mkdir()
    (out / "metrics_demo.csv").write_text("a,b\n1,2\n", encoding="utf-8")
    (out / "preview_demo.mp4").write_bytes(b"mp4content")
    (out / "subdir").mkdir()  # dirs should be excluded

    manifest = build_outputs_manifest(out)
    names = [e["name"] for e in manifest]
    assert "metrics_demo.csv" in names
    assert "preview_demo.mp4" in names
    assert "subdir" not in names
    # each entry has a size string
    for entry in manifest:
        assert "B" in entry["size"] or "KB" in entry["size"]

    # Non-existent dir
    assert build_outputs_manifest(tmp_path / "nope") == []


def test_format_preview_download_meta_with_and_without_file(tmp_path: Path) -> None:
    out = tmp_path / "output"
    out.mkdir()
    vid = out / "preview_solutions_demo.mp4"
    vid.write_bytes(b"fakevideo")

    result = discover_preview_video(out)
    meta = format_preview_download_meta(result)
    assert meta["exists"] == "yes"
    assert meta["filename"] == "preview_solutions_demo.mp4"
    assert meta["mime"] == "video/mp4"
    assert str(out) in meta["path"]

    # Missing preview
    empty = tmp_path / "empty"
    empty.mkdir()
    result_empty = discover_preview_video(empty)
    meta_empty = format_preview_download_meta(result_empty)
    assert meta_empty["exists"] == "no"
    assert meta_empty["filename"] == ""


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


def test_open_folder_command_contains_path() -> None:
    cmd = open_folder_command("/some/output/dir")
    assert "/some/output/dir" in cmd
    # Must start with one of the known OS openers
    assert cmd.startswith("open ") or cmd.startswith("explorer ") or cmd.startswith("xdg-open ")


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


def test_local_path_mode_validation_missing_path() -> None:
    ok, p, msg = validate_local_video_path("")
    assert ok is False
    assert "No path" in msg


def test_local_path_mode_validation_nonexistent(tmp_path: Path) -> None:
    ok, p, msg = validate_local_video_path(str(tmp_path / "no_such_file.mp4"))
    assert ok is False
    assert "does not exist" in msg


def test_local_path_mode_validation_wrong_extension(tmp_path: Path) -> None:
    txt = tmp_path / "notes.txt"
    txt.write_text("hello")
    ok, p, msg = validate_local_video_path(str(txt))
    assert ok is False
    assert "Unsupported extension" in msg


def test_local_path_mode_validation_success(tmp_path: Path) -> None:
    vid = tmp_path / "clip.mp4"
    vid.write_bytes(b"mp4")
    ok, p, msg = validate_local_video_path(str(vid))
    assert ok is True
    assert p is not None
    assert p.is_absolute()
    assert msg == ""


def test_cleanup_runtime_upload(tmp_path: Path) -> None:
    base = tmp_path / "runtime_uploads"
    upload_dir = base / "20260222" / "abc-def"
    upload_dir.mkdir(parents=True)
    (upload_dir / "clip.mp4").write_bytes(b"vid")

    # Should succeed
    assert cleanup_runtime_upload(upload_dir, allowed_base=base) is True
    assert not upload_dir.exists()

    # Should fail: outside allowed base
    other = tmp_path / "other"
    other.mkdir()
    assert cleanup_runtime_upload(other, allowed_base=base) is False

    # Should fail: equal to base
    assert cleanup_runtime_upload(base, allowed_base=base) is False


def test_runtime_uploads_disk_usage(tmp_path: Path) -> None:
    repo = tmp_path / "queueflow"
    uploads = repo / "data" / "raw_videos" / "runtime_uploads" / "20260222" / "uid1"
    uploads.mkdir(parents=True)
    (uploads / "a.mp4").write_bytes(b"x" * 100)
    (uploads / "b.mp4").write_bytes(b"y" * 50)

    usage = runtime_uploads_disk_usage(repo)
    assert usage["total_bytes"] == 150
    assert usage["file_count"] == 2
    assert usage["folder_count"] >= 1
    assert "B" in str(usage["total_human"])

    # Empty repo
    empty = runtime_uploads_disk_usage(tmp_path / "empty")
    assert empty["total_bytes"] == 0
    assert empty["file_count"] == 0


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
