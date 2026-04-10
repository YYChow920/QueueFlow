from __future__ import annotations

"""Combined workflow, UI, path-resolution, and report-adjacent tests."""

import csv
import json
import subprocess
import sys
from pathlib import Path

import pytest
import yaml

REPO_ROOT = Path(__file__).resolve().parents[1]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from scripts.ui_metrics import (
    build_forecast_summary,
    build_observation_summary,
    classify_occupancy_level,
    compute_headcount_summary,
    generate_forecast_projection,
    queue_state_badge,
)
from scripts.ui_workflow_files import (
    DiscoveredArtefact,
    build_command,
    build_last_run_payload,
    build_outputs_zip,
    create_runtime_config_from_template,
    detect_video_mime,
    discover_forecast_csv,
    discover_metrics_csv,
    discover_preview_video,
    discover_report,
    final_demo_run_readiness,
    output_dir_file_listing,
    parse_forecast_table,
    persist_uploaded_video,
    resolve_final_demo_run_config,
    sanitise_display_path,
    summarize_outcomes,
    upload_size_guard,
    uploaded_video_preview_meta,
)
from src.core import QueueFlowConfig, _infer_project_root, load_config


# --- test_artefact_discovery.py ---

# =====================================================================
# discover_metrics_csv
# =====================================================================


class TestDiscoverMetricsCsv:
    """Tests for discover_metrics_csv()."""

    def test_returns_discovered_artefact(self, tmp_path):
        result = discover_metrics_csv(tmp_path)
        assert isinstance(result, DiscoveredArtefact)

    def test_no_files_returns_none_with_reason(self, tmp_path):
        result = discover_metrics_csv(tmp_path)
        assert result.path is None
        assert "No metrics_*.csv" in result.reason

    def test_finds_metrics_csv(self, tmp_path):
        f = tmp_path / "metrics_vid1.csv"
        f.write_text("occupancy\n10\n")
        result = discover_metrics_csv(tmp_path)
        assert result.path is not None
        assert result.path.name == "metrics_vid1.csv"
        assert result.reason == ""

    def test_prefers_solutions_when_enabled(self, tmp_path):
        f1 = tmp_path / "metrics_vid1.csv"
        f1.write_text("occupancy\n10\n")
        f2 = tmp_path / "metrics_solutions_vid1.csv"
        f2.write_text("occupancy\n20\n")
        result = discover_metrics_csv(tmp_path, prefer_solutions=True)
        assert result.path is not None
        assert "solutions" in result.path.name

    def test_falls_back_to_non_solutions(self, tmp_path):
        f1 = tmp_path / "metrics_vid1.csv"
        f1.write_text("occupancy\n10\n")
        result = discover_metrics_csv(tmp_path, prefer_solutions=True)
        assert result.path is not None
        assert result.path.name == "metrics_vid1.csv"

    def test_excludes_binned_prefix(self, tmp_path):
        # binned_metrics_* should NOT be matched
        f = tmp_path / "binned_metrics_vid1.csv"
        f.write_text("occupancy\n10\n")
        result = discover_metrics_csv(tmp_path)
        # binned_ files don't start with "metrics_" so glob shouldn't match
        # but even if it did, the filter excludes them
        assert result.path is None or result.path.name.startswith("metrics_")

    def test_nonexistent_dir(self):
        result = discover_metrics_csv("/nonexistent/path/xyz")
        assert result.path is None
        assert "does not exist" in result.reason

    def test_picks_newest_by_mtime(self, tmp_path):
        import time
        f1 = tmp_path / "metrics_old.csv"
        f1.write_text("occupancy\n10\n")
        time.sleep(0.05)
        f2 = tmp_path / "metrics_new.csv"
        f2.write_text("occupancy\n20\n")
        result = discover_metrics_csv(tmp_path, prefer_solutions=False)
        assert result.path is not None
        assert result.path.name == "metrics_new.csv"


# =====================================================================
# discover_forecast_csv
# =====================================================================


class TestDiscoverForecastCsv:
    """Tests for discover_forecast_csv()."""

    def test_no_files(self, tmp_path):
        result = discover_forecast_csv(tmp_path)
        assert result.path is None
        assert "No forecast_*.csv" in result.reason

    def test_finds_forecast(self, tmp_path):
        f = tmp_path / "forecast_vid1.csv"
        f.write_text("horizon_step,occupancy_pred\n1,5\n")
        result = discover_forecast_csv(tmp_path)
        assert result.path is not None
        assert result.path.name == "forecast_vid1.csv"

    def test_nonexistent_dir(self):
        result = discover_forecast_csv("/nonexistent/xyz")
        assert result.path is None


# =====================================================================
# discover_report
# =====================================================================


class TestDiscoverReport:
    """Tests for discover_report()."""

    def test_no_files(self, tmp_path):
        result = discover_report(tmp_path)
        assert result.path is None

    def test_finds_report(self, tmp_path):
        f = tmp_path / "report_vid1.md"
        f.write_text("# Report\n")
        result = discover_report(tmp_path)
        assert result.path is not None
        assert result.path.name == "report_vid1.md"
# =====================================================================
# output_dir_file_listing
# =====================================================================


class TestOutputDirFileListing:
    """Tests for output_dir_file_listing()."""

    def test_empty_dir(self, tmp_path):
        assert output_dir_file_listing(tmp_path) == []

    def test_lists_files_sorted(self, tmp_path):
        (tmp_path / "b.csv").write_text("")
        (tmp_path / "a.txt").write_text("")
        (tmp_path / "c.json").write_text("")
        result = output_dir_file_listing(tmp_path)
        assert result == ["a.txt", "b.csv", "c.json"]

    def test_excludes_subdirs(self, tmp_path):
        (tmp_path / "file.csv").write_text("")
        (tmp_path / "subdir").mkdir()
        result = output_dir_file_listing(tmp_path)
        assert result == ["file.csv"]

    def test_nonexistent_dir(self):
        assert output_dir_file_listing("/nonexistent/xyz") == []


# =====================================================================
# create_runtime_config_from_template — forecast_bin_seconds enforcement
# =====================================================================


class TestRuntimeConfigForecastOverride:
    """Verify create_runtime_config_from_template sets forecast_bin_seconds=600."""

    def _make_template(self, tmp_path: Path) -> Path:
        """Create a minimal template config."""
        cfg = tmp_path / "configs" / "template.yaml"
        cfg.parent.mkdir(parents=True, exist_ok=True)
        cfg.write_text(yaml.safe_dump({
            "video_id": "test_vid",
            "input_video_path": "data/raw_videos/test.mp4",
            "output_dir": "data/processed/test",
        }), encoding="utf-8")
        return cfg

    def _make_video(self, tmp_path: Path) -> Path:
        """Create a dummy video file."""
        vid = tmp_path / "data" / "raw_videos" / "runtime_uploads" / "clip.mp4"
        vid.parent.mkdir(parents=True, exist_ok=True)
        vid.write_bytes(b"\x00" * 100)
        return vid

    def test_forecast_bin_seconds_is_600(self, tmp_path):
        tmpl = self._make_template(tmp_path)
        vid = self._make_video(tmp_path)
        result = create_runtime_config_from_template(
            tmp_path,
            template_config=tmpl,
            uploaded_video_path=vid,
            run_id="test_001",
        )
        cfg = yaml.safe_load(result.read_text(encoding="utf-8"))
        assert cfg["forecast_bin_seconds"] == 600

    def test_forecast_horizon_seconds_default(self, tmp_path):
        tmpl = self._make_template(tmp_path)
        vid = self._make_video(tmp_path)
        result = create_runtime_config_from_template(
            tmp_path,
            template_config=tmpl,
            uploaded_video_path=vid,
        )
        cfg = yaml.safe_load(result.read_text(encoding="utf-8"))
        assert cfg.get("forecast_horizon_seconds", 1800) == 1800

    def test_does_not_overwrite_existing_horizon(self, tmp_path):
        """If template already has forecast_horizon_seconds, keep it."""
        cfg_path = tmp_path / "configs" / "template.yaml"
        cfg_path.parent.mkdir(parents=True, exist_ok=True)
        cfg_path.write_text(yaml.safe_dump({
            "video_id": "test_vid",
            "input_video_path": "data/raw_videos/test.mp4",
            "output_dir": "data/processed/test",
            "forecast_horizon_seconds": 3600,
        }), encoding="utf-8")
        vid = self._make_video(tmp_path)
        result = create_runtime_config_from_template(
            tmp_path,
            template_config=cfg_path,
            uploaded_video_path=vid,
        )
        cfg = yaml.safe_load(result.read_text(encoding="utf-8"))
        # setdefault should keep the existing 3600
        assert cfg["forecast_horizon_seconds"] == 3600


# =====================================================================
# compute_headcount_summary from synthetic metrics CSV
# =====================================================================


class TestHeadcountSummaryFromSyntheticCsv:
    """Test compute_headcount_summary with synthetic data."""

    def _write_metrics_csv(self, tmp_path: Path, rows: list[dict]) -> Path:
        p = tmp_path / "metrics_test.csv"
        if not rows:
            p.write_text("occupancy\n")
            return p
        with p.open("w", newline="", encoding="utf-8") as f:
            w = csv.DictWriter(f, fieldnames=list(rows[0].keys()))
            w.writeheader()
            w.writerows(rows)
        return p

    def test_basic_summary(self, tmp_path):
        p = self._write_metrics_csv(tmp_path, [
            {"occupancy": "5"},
            {"occupancy": "10"},
            {"occupancy": "15"},
        ])
        result = compute_headcount_summary(p)
        assert result["frame_count"] == 3
        assert result["current_occupancy"] == 15.0
        assert result["avg_occupancy"] == 10.0
        assert result["peak_occupancy"] == 15.0

    def test_with_inflow_outflow(self, tmp_path):
        p = self._write_metrics_csv(tmp_path, [
            {"occupancy": "5", "inflow": "2", "outflow": "1"},
            {"occupancy": "10", "inflow": "3", "outflow": "1"},
        ])
        result = compute_headcount_summary(p)
        assert result["total_inflow"] == 5.0
        assert result["total_outflow"] == 2.0
        assert result["net_flow"] == 3.0

    def test_empty_csv(self, tmp_path):
        p = self._write_metrics_csv(tmp_path, [])
        result = compute_headcount_summary(p)
        assert result["frame_count"] == 0
        assert result["current_occupancy"] is None

    def test_none_path(self):
        result = compute_headcount_summary(None)
        assert result["frame_count"] == 0

    # P16.25: Schema adapter tests

    def test_alias_queue_count(self, tmp_path):
        """Occupancy read from 'queue_count' alias."""
        p = self._write_metrics_csv(tmp_path, [
            {"queue_count": "7"},
            {"queue_count": "12"},
        ])
        result = compute_headcount_summary(p)
        assert result["frame_count"] == 2
        assert result["current_occupancy"] == 12.0
        assert result["occupancy_column_used"] == "queue_count"

    def test_alias_person_count(self, tmp_path):
        """Occupancy read from 'person_count' alias."""
        p = self._write_metrics_csv(tmp_path, [
            {"person_count": "3"},
        ])
        result = compute_headcount_summary(p)
        assert result["frame_count"] == 1
        assert result["occupancy_column_used"] == "person_count"

    def test_alias_in_count_out_count(self, tmp_path):
        """Inflow/outflow read from 'in_count'/'out_count' aliases."""
        p = self._write_metrics_csv(tmp_path, [
            {"occupancy": "5", "in_count": "2", "out_count": "1"},
        ])
        result = compute_headcount_summary(p)
        assert result["total_inflow"] == 2.0
        assert result["total_outflow"] == 1.0

    def test_columns_found_diagnostic(self, tmp_path):
        """Result includes columns_found from CSV header."""
        p = self._write_metrics_csv(tmp_path, [
            {"occupancy": "5", "inflow": "2", "outflow": "1"},
        ])
        result = compute_headcount_summary(p)
        assert "occupancy" in result["columns_found"]
        assert "inflow" in result["columns_found"]

    def test_csv_path_and_size_diagnostic(self, tmp_path):
        """Result includes csv_path and csv_size_bytes."""
        p = self._write_metrics_csv(tmp_path, [
            {"occupancy": "5"},
        ])
        result = compute_headcount_summary(p)
        assert result["csv_path"] == str(p)
        assert isinstance(result["csv_size_bytes"], int)
        assert result["csv_size_bytes"] > 0

    def test_no_matching_columns(self, tmp_path):
        """CSV with unknown columns → frame_count=0 but columns_found populated."""
        p = self._write_metrics_csv(tmp_path, [
            {"weird_col": "5", "other_col": "2"},
        ])
        result = compute_headcount_summary(p)
        assert result["frame_count"] == 0
        assert result["current_occupancy"] is None
        assert "weird_col" in result["columns_found"]
        assert result["occupancy_column_used"] is None

    def test_columns_expected_always_present(self):
        """Result always has columns_expected."""
        result = compute_headcount_summary(None)
        assert isinstance(result["columns_expected"], list)
        assert len(result["columns_expected"]) > 0


# =====================================================================
# generate_forecast_projection — always 3 rows
# =====================================================================


class TestForecastProjectionAlways3Rows:
    """Verify generate_forecast_projection always produces exactly 3 rows."""

    def test_projection_from_empty_headcount(self):
        hc = {"current_occupancy": None, "total_inflow": None, "total_outflow": None, "frame_count": 0}
        rows, method = generate_forecast_projection(hc, horizon_steps=3, step_seconds=600)
        assert len(rows) == 3
        assert method == "projection"

    def test_projection_from_simple_headcount(self):
        hc = {
            "current_occupancy": 10.0,
            "total_inflow": 5.0,
            "total_outflow": 3.0,
            "frame_count": 100,
        }
        rows, method = generate_forecast_projection(hc, horizon_steps=3, step_seconds=600)
        assert len(rows) == 3
        assert method == "projection"
        # Check offsets are 10, 20, 30
        offsets = [int(r["t_offset_min"]) for r in rows]
        assert offsets == [10, 20, 30]

    def test_each_row_has_required_keys(self):
        hc = {"current_occupancy": 5.0, "total_inflow": None, "total_outflow": None, "frame_count": 50}
        rows, _ = generate_forecast_projection(hc, horizon_steps=3, step_seconds=600)
        for row in rows:
            assert "t_offset_min" in row
            assert "predicted_occupancy" in row
            assert "state" in row

    def test_ml_method_when_existing_rows_sufficient(self):
        """If existing forecast has enough rows, method should be ml."""
        existing = [
            {"horizon_step": str(i), "occupancy_pred": str(10 + i), "bin_seconds": "300"}
            for i in range(1, 25)  # 24 rows at 5-min bins = 2 hours
        ]
        hc = {"current_occupancy": 10.0, "total_inflow": None, "total_outflow": None, "frame_count": 50}
        rows, method = generate_forecast_projection(
            hc, horizon_steps=3, step_seconds=600, existing_forecast_rows=existing,
        )
        assert len(rows) == 3
        assert method == "ml"

    def test_fallback_when_existing_rows_empty(self):
        hc = {"current_occupancy": 10.0, "total_inflow": None, "total_outflow": None, "frame_count": 50}
        rows, method = generate_forecast_projection(
            hc, horizon_steps=3, step_seconds=600, existing_forecast_rows=[],
        )
        assert len(rows) == 3
        assert method == "projection"


# =====================================================================
# P16.28: classify_occupancy_level + build_observation_summary
# =====================================================================


class TestClassifyOccupancyLevel:
    """Verify occupancy count → level classification."""

    def test_low_range_zero(self):
        r = classify_occupancy_level(0)
        assert r["level"] == "Low"
        assert "0–20" in r["range"]

    def test_low_range_20(self):
        r = classify_occupancy_level(20)
        assert r["level"] == "Low"

    def test_medium_range_21(self):
        r = classify_occupancy_level(21)
        assert r["level"] == "Medium"
        assert "21–50" in r["range"]

    def test_medium_range_50(self):
        r = classify_occupancy_level(50)
        assert r["level"] == "Medium"

    def test_high_range_51(self):
        r = classify_occupancy_level(51)
        assert r["level"] == "High"
        assert "51–100" in r["range"]

    def test_high_range_100(self):
        r = classify_occupancy_level(100)
        assert r["level"] == "High"

    def test_very_high_101(self):
        r = classify_occupancy_level(101)
        assert r["level"] == "Very High"
        assert "101+" in r["range"]

    def test_very_high_large(self):
        r = classify_occupancy_level(500)
        assert r["level"] == "Very High"
        assert r["emoji"] == "🔴"

    def test_none_returns_na(self):
        r = classify_occupancy_level(None)
        assert r["level"] == "N/A"

    def test_float_rounds(self):
        """10.7 → rounds to 11 → still Low."""
        r = classify_occupancy_level(10.7)
        assert r["level"] == "Low"

    def test_float_boundary(self):
        """20.6 → rounds to 21 → Medium."""
        r = classify_occupancy_level(20.6)
        assert r["level"] == "Medium"

    def test_emoji_low(self):
        assert classify_occupancy_level(5)["emoji"] == "🟢"

    def test_emoji_medium(self):
        assert classify_occupancy_level(30)["emoji"] == "🟡"

    def test_emoji_high(self):
        assert classify_occupancy_level(75)["emoji"] == "🟠"


class TestBuildObservationSummary:
    """Verify observation summary is built from headcount data."""

    def test_basic_summary(self):
        hc = {
            "current_occupancy": 15.0,
            "avg_occupancy": 35.0,
            "peak_occupancy": 80.0,
        }
        obs = build_observation_summary(hc)
        assert obs["current"]["level"] == "Low"
        assert obs["average"]["level"] == "Medium"
        assert obs["peak"]["level"] == "High"

    def test_all_very_high(self):
        hc = {
            "current_occupancy": 200.0,
            "avg_occupancy": 150.0,
            "peak_occupancy": 300.0,
        }
        obs = build_observation_summary(hc)
        assert obs["current"]["level"] == "Very High"
        assert obs["average"]["level"] == "Very High"
        assert obs["peak"]["level"] == "Very High"

    def test_none_values(self):
        hc = {
            "current_occupancy": None,
            "avg_occupancy": None,
            "peak_occupancy": None,
        }
        obs = build_observation_summary(hc)
        assert obs["current"]["level"] == "N/A"
        assert obs["average"]["level"] == "N/A"
        assert obs["peak"]["level"] == "N/A"

    def test_empty_dict(self):
        obs = build_observation_summary({})
        assert obs["current"]["level"] == "N/A"


class TestHeadcountSummaryIncludesObservation:
    """compute_headcount_summary should embed observation_summary."""

    def _write_csv(self, tmp_path, rows):
        p = tmp_path / "metrics.csv"
        if not rows:
            p.write_text("occupancy\n")
            return p
        with p.open("w", newline="", encoding="utf-8") as f:
            w = csv.DictWriter(f, fieldnames=list(rows[0].keys()))
            w.writeheader()
            w.writerows(rows)
        return p

    def test_observation_present(self, tmp_path):
        p = self._write_csv(tmp_path, [{"occupancy": "10"}, {"occupancy": "25"}, {"occupancy": "60"}])
        result = compute_headcount_summary(p)
        obs = result["observation_summary"]
        # current=60 → High, avg=31.67 → Medium, peak=60 → High
        assert obs["current"]["level"] == "High"
        assert obs["average"]["level"] == "Medium"
        assert obs["peak"]["level"] == "High"

    def test_observation_none_path(self):
        result = compute_headcount_summary(None)
        obs = result["observation_summary"]
        assert obs["current"]["level"] == "N/A"


# =====================================================================
# P16.29 — Unique persons (deduplicated count) tests
# =====================================================================


class TestHeadcountSummaryUniquePerson:
    """compute_headcount_summary should read unique_persons column."""

    def _write_csv(self, tmp_path, rows):
        p = tmp_path / "metrics.csv"
        if not rows:
            p.write_text("occupancy\n")
            return p
        with p.open("w", newline="", encoding="utf-8") as f:
            w = csv.DictWriter(f, fieldnames=list(rows[0].keys()))
            w.writeheader()
            w.writerows(rows)
        return p

    def test_unique_persons_present(self, tmp_path):
        """total_unique_persons should be the max unique_persons across windows."""
        p = self._write_csv(tmp_path, [
            {"occupancy": "5", "inflow": "2", "outflow": "1", "unique_persons": "3"},
            {"occupancy": "8", "inflow": "1", "outflow": "0", "unique_persons": "5"},
            {"occupancy": "4", "inflow": "0", "outflow": "2", "unique_persons": "5"},
        ])
        result = compute_headcount_summary(p)
        assert result["total_unique_persons"] == 5.0
        assert result["max_unique_per_window"] == 5.0

    def test_unique_persons_missing_column(self, tmp_path):
        """Without unique_persons column, fields should be None."""
        p = self._write_csv(tmp_path, [
            {"occupancy": "10", "inflow": "2", "outflow": "1"},
        ])
        result = compute_headcount_summary(p)
        assert result["total_unique_persons"] is None
        assert result["max_unique_per_window"] is None

    def test_unique_persons_none_path(self):
        """None CSV path → unique person fields are None."""
        result = compute_headcount_summary(None)
        assert result["total_unique_persons"] is None
        assert result["max_unique_per_window"] is None

    def test_unique_persons_in_columns_expected(self):
        """columns_expected should include 'unique_persons'."""
        result = compute_headcount_summary(None)
        assert "unique_persons" in result["columns_expected"]

    def test_unique_persons_single_window(self, tmp_path):
        """Single row with unique_persons."""
        p = self._write_csv(tmp_path, [
            {"occupancy": "3", "unique_persons": "2"},
        ])
        result = compute_headcount_summary(p)
        assert result["total_unique_persons"] == 2.0


# --- test_local_ui_workflow.py ---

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


# --- test_path_resolution.py ---

# ---------------------------------------------------------------------------
# Minimal YAML template helper
# ---------------------------------------------------------------------------

_TEMPLATE_BODY = {
    "video_id": "test_vid",
    "input_video_path": "data/raw_videos/test.mp4",
    "output_dir": "data/processed/test",
    "roi_polygon": [[0, 0], [1, 0], [1, 1], [0, 1]],
    "entry_line": [[0, 0], [1, 0]],
    "exit_line": [[0, 1], [1, 1]],
    "frame_sample_fps": 5,
    "window_seconds": 2,
}


def _write_template(repo: Path) -> Path:
    tmpl = repo / "configs" / "template.yaml"
    tmpl.parent.mkdir(parents=True, exist_ok=True)
    tmpl.write_text(yaml.safe_dump(_TEMPLATE_BODY), encoding="utf-8")
    return tmpl


def _write_video(repo: Path, sub: str = "runtime_uploads/test_001") -> Path:
    vid = repo / "data" / "raw_videos" / sub / "clip.mp4"
    vid.parent.mkdir(parents=True, exist_ok=True)
    vid.write_bytes(b"\x00" * 100)
    return vid


# =====================================================================
# _infer_project_root
# =====================================================================


class TestInferProjectRoot:
    """Verify _infer_project_root for top-level and nested config dirs."""

    def test_top_level_configs(self, tmp_path: Path) -> None:
        """configs/*.yaml → parent of configs."""
        cfg = tmp_path / "configs" / "demo.yaml"
        cfg.parent.mkdir(parents=True, exist_ok=True)
        cfg.write_text("x: 1", encoding="utf-8")
        assert _infer_project_root(cfg) == tmp_path

    def test_nested_runtime_uploads(self, tmp_path: Path) -> None:
        """configs/runtime_uploads/*.yaml → grandparent of configs."""
        cfg = tmp_path / "configs" / "runtime_uploads" / "on_location_001.yaml"
        cfg.parent.mkdir(parents=True, exist_ok=True)
        cfg.write_text("x: 1", encoding="utf-8")
        assert _infer_project_root(cfg) == tmp_path

    def test_nested_handheld_real(self, tmp_path: Path) -> None:
        """configs/handheld_real/*.yaml → same project root."""
        cfg = tmp_path / "configs" / "handheld_real" / "cam.yaml"
        cfg.parent.mkdir(parents=True, exist_ok=True)
        cfg.write_text("x: 1", encoding="utf-8")
        assert _infer_project_root(cfg) == tmp_path

    def test_deeply_nested(self, tmp_path: Path) -> None:
        """configs/a/b/c.yaml → still finds configs ancestor."""
        cfg = tmp_path / "configs" / "a" / "b" / "c.yaml"
        cfg.parent.mkdir(parents=True, exist_ok=True)
        cfg.write_text("x: 1", encoding="utf-8")
        assert _infer_project_root(cfg) == tmp_path

    def test_no_configs_ancestor_fallback(self, tmp_path: Path) -> None:
        """Config not under any 'configs' dir → fallback to parent."""
        cfg = tmp_path / "random_dir" / "config.yaml"
        cfg.parent.mkdir(parents=True, exist_ok=True)
        cfg.write_text("x: 1", encoding="utf-8")
        # Falls back to resolved parent
        assert _infer_project_root(cfg) == cfg.resolve().parent


# =====================================================================
# create_runtime_config_from_template — absolute path fix
# =====================================================================


class TestRuntimeConfigAbsolutePath:
    """P16.26 Fix A: create_runtime_config_from_template must write
    an absolute input_video_path."""

    def test_input_video_path_is_absolute(self, tmp_path: Path) -> None:
        repo = tmp_path / "queueflow"
        tmpl = _write_template(repo)
        vid = _write_video(repo)
        cfg_path = create_runtime_config_from_template(
            repo,
            template_config=tmpl,
            uploaded_video_path=vid,
            run_id="test_abs",
        )
        raw = yaml.safe_load(cfg_path.read_text(encoding="utf-8"))
        assert Path(raw["input_video_path"]).is_absolute(), (
            f"Expected absolute path, got: {raw['input_video_path']}"
        )

    def test_absolute_path_points_to_real_file(self, tmp_path: Path) -> None:
        repo = tmp_path / "queueflow"
        tmpl = _write_template(repo)
        vid = _write_video(repo)
        cfg_path = create_runtime_config_from_template(
            repo,
            template_config=tmpl,
            uploaded_video_path=vid,
            run_id="test_abs2",
        )
        raw = yaml.safe_load(cfg_path.read_text(encoding="utf-8"))
        assert Path(raw["input_video_path"]).exists()

    def test_output_dir_remains_relative(self, tmp_path: Path) -> None:
        """output_dir should stay relative (repo-relative convention)."""
        repo = tmp_path / "queueflow"
        tmpl = _write_template(repo)
        vid = _write_video(repo)
        cfg_path = create_runtime_config_from_template(
            repo,
            template_config=tmpl,
            uploaded_video_path=vid,
            run_id="test_rel",
        )
        raw = yaml.safe_load(cfg_path.read_text(encoding="utf-8"))
        assert not Path(raw["output_dir"]).is_absolute()


# =====================================================================
# load_config with runtime_uploads config — end-to-end
# =====================================================================


class TestLoadConfigRuntimeUploads:
    """P16.26 end-to-end: load_config must resolve paths correctly
    when the config lives in configs/runtime_uploads/."""

    def _make_full_config(
        self, repo: Path, *, video_path: str, output_dir: str = "data/processed/test"
    ) -> Path:
        """Write a valid config under configs/runtime_uploads/."""
        body = dict(_TEMPLATE_BODY)
        body["input_video_path"] = video_path
        body["output_dir"] = output_dir
        cfg = repo / "configs" / "runtime_uploads" / "on_location_e2e.yaml"
        cfg.parent.mkdir(parents=True, exist_ok=True)
        cfg.write_text(yaml.safe_dump(body), encoding="utf-8")
        return cfg

    def test_absolute_video_path_resolves(self, tmp_path: Path) -> None:
        """Config with absolute input_video_path → load_config returns it as-is."""
        repo = tmp_path / "queueflow"
        vid = _write_video(repo, sub="runtime_uploads/e2e")
        cfg_path = self._make_full_config(repo, video_path=str(vid.resolve()))
        qf = load_config(cfg_path)
        assert isinstance(qf, QueueFlowConfig)
        assert qf.input_video_path == vid.resolve()
        assert qf.input_video_path.exists()

    def test_relative_video_path_resolves_via_project_root(self, tmp_path: Path) -> None:
        """Config with relative input_video_path → resolves against project root."""
        repo = tmp_path / "queueflow"
        rel = "data/raw_videos/test.mp4"
        # Create the video at repo / rel
        (repo / rel).parent.mkdir(parents=True, exist_ok=True)
        (repo / rel).write_bytes(b"\x00" * 10)
        cfg_path = self._make_full_config(repo, video_path=rel)
        qf = load_config(cfg_path)
        # The resolved path should be under repo, NOT under configs/runtime_uploads
        assert qf.input_video_path == (repo / rel).resolve()
        assert qf.input_video_path.exists()

    def test_relative_output_dir_resolves_correctly(self, tmp_path: Path) -> None:
        """output_dir: data/processed/X → resolves against project root."""
        repo = tmp_path / "queueflow"
        vid = _write_video(repo, sub="runtime_uploads/od")
        cfg_path = self._make_full_config(
            repo,
            video_path=str(vid.resolve()),
            output_dir="data/processed/on_location_od",
        )
        qf = load_config(cfg_path)
        expected = (repo / "data" / "processed" / "on_location_od").resolve()
        assert qf.output_dir == expected


# =====================================================================
# Full round-trip: upload → template → load_config → sanity check
# =====================================================================


class TestRoundTripRuntimeConfig:
    """The entire on-location flow: upload video, create runtime config,
    load_config, verify input_video_path.exists()."""

    def test_round_trip(self, tmp_path: Path) -> None:
        repo = tmp_path / "queueflow"
        tmpl = _write_template(repo)

        # Step 1: Save uploaded video
        vid, _ = persist_uploaded_video(repo, filename="ocean_park.mp4", content=b"RIFF" * 25)
        assert vid.exists()

        # Step 2: Create runtime config from template
        cfg_path = create_runtime_config_from_template(
            repo,
            template_config=tmpl,
            uploaded_video_path=vid,
            run_id="RT1",
        )
        assert cfg_path.exists()

        # Step 3: load_config (what 00_sanity_check_inputs does)
        qf = load_config(cfg_path)

        # Step 4: Sanity check — input_video_path must exist
        assert qf.input_video_path.exists(), (
            f"Sanity check FAIL: {qf.input_video_path} does not exist"
        )
        # And it should point to the uploaded video
        assert qf.input_video_path.resolve() == vid.resolve()


# --- test_sanity_check_missing_clip_message.py ---

def test_sanity_check_missing_clip_prints_ui_hint(tmp_path: Path) -> None:
    cfg_path = tmp_path / "missing_clip.yaml"
    cfg_path.write_text(
        """
input_video_path: data/raw_videos/this_file_should_not_exist.mp4
output_dir: data/processed/_tmp_missing_clip

detector_weights_path: yolov8n.pt

frame_sample_fps: 5
resize_width: 640
window_seconds: 2

roi_polygon:
  - [0, 0]
  - [10, 0]
  - [10, 10]
  - [0, 10]

entry_line:
  - [0, 5]
  - [10, 5]
exit_line:
  - [0, 2]
  - [10, 2]

entry_direction: ANY
exit_direction: ANY

forecast_bin_seconds: 10
forecast_horizon_minutes: 120
forecast_mode: projection
projection_step_seconds: 10
rate_estimation_window_seconds: 60
scenario_busy_lambda_multiplier: 1.2
scenario_relief_mu_multiplier: 1.3

recommend_occupancy_high_threshold: 30
recommend_net_inflow_threshold: 5
recommend_stagnation_threshold: 0.6
recommend_persistence_steps: 2
""".lstrip(),
        encoding="utf-8",
    )

    repo_root = Path(__file__).resolve().parents[1]
    app_core_path = repo_root / "src." / "2.app_core.py"
    result = subprocess.run(
        [sys.executable, str(app_core_path), "review", "sanity", "--config", str(cfg_path)],
        cwd=str(repo_root),
        capture_output=True,
        text=True,
    )

    # Missing clip should still be a failure.
    assert result.returncode == 1

    combined = (result.stdout + "\n" + result.stderr).lower()
    assert "launch_ui.py" in combined
    assert "upload a short local video" in combined
    assert "configs/mobile_cam1.yaml" in combined


# --- test_ui_headcount.py ---

# ---------------------------------------------------------------------------
# Fixtures — synthetic metrics CSV
# ---------------------------------------------------------------------------


def _write_metrics_csv(
    path: Path,
    rows: list[dict[str, str]],
) -> Path:
    """Write a tiny metrics CSV with given rows."""
    fieldnames = list(rows[0].keys()) if rows else ["occupancy"]
    with path.open("w", encoding="utf-8", newline="") as f:
        w = csv.DictWriter(f, fieldnames=fieldnames)
        w.writeheader()
        w.writerows(rows)
    return path


@pytest.fixture()
def basic_metrics_csv(tmp_path: Path) -> Path:
    """Metrics CSV with occupancy only (no inflow/outflow)."""
    rows = [
        {"occupancy": "3"},
        {"occupancy": "5"},
        {"occupancy": "8"},
        {"occupancy": "6"},
        {"occupancy": "10"},
    ]
    return _write_metrics_csv(tmp_path / "metrics_test.csv", rows)


@pytest.fixture()
def full_metrics_csv(tmp_path: Path) -> Path:
    """Metrics CSV with occupancy + inflow + outflow."""
    rows = [
        {"occupancy": "2", "inflow": "3", "outflow": "1"},
        {"occupancy": "4", "inflow": "2", "outflow": "1"},
        {"occupancy": "7", "inflow": "4", "outflow": "1"},
        {"occupancy": "5", "inflow": "1", "outflow": "2"},
    ]
    return _write_metrics_csv(tmp_path / "metrics_full.csv", rows)


# ---------------------------------------------------------------------------
# compute_headcount_summary
# ---------------------------------------------------------------------------


class TestComputeHeadcountSummary:

    def test_returns_dict(self, basic_metrics_csv: Path) -> None:
        result = compute_headcount_summary(basic_metrics_csv)
        assert isinstance(result, dict)

    def test_json_serialisable(self, basic_metrics_csv: Path) -> None:
        result = compute_headcount_summary(basic_metrics_csv)
        text = json.dumps(result)
        assert isinstance(json.loads(text), dict)

    def test_basic_occupancy_values(self, basic_metrics_csv: Path) -> None:
        r = compute_headcount_summary(basic_metrics_csv)
        assert r["current_occupancy"] == 10.0  # last row
        assert r["peak_occupancy"] == 10.0
        assert r["avg_occupancy"] == pytest.approx(6.4, abs=0.01)  # (3+5+8+6+10)/5
        assert r["frame_count"] == 5

    def test_no_inflow_outflow_when_absent(self, basic_metrics_csv: Path) -> None:
        r = compute_headcount_summary(basic_metrics_csv)
        assert r["total_inflow"] is None
        assert r["total_outflow"] is None
        assert r["net_flow"] is None

    def test_full_with_inflow_outflow(self, full_metrics_csv: Path) -> None:
        r = compute_headcount_summary(full_metrics_csv)
        assert r["total_inflow"] == 10.0  # 3+2+4+1
        assert r["total_outflow"] == 5.0  # 1+1+1+2
        assert r["net_flow"] == 5.0

    def test_missing_file(self) -> None:
        r = compute_headcount_summary(Path("/nonexistent/metrics.csv"))
        assert r["frame_count"] == 0
        assert r["current_occupancy"] is None

    def test_none_input(self) -> None:
        r = compute_headcount_summary(None)
        assert r["frame_count"] == 0

    def test_empty_csv(self, tmp_path: Path) -> None:
        p = tmp_path / "empty.csv"
        p.write_text("occupancy\n", encoding="utf-8")
        r = compute_headcount_summary(p)
        assert r["frame_count"] == 0
        assert r["current_occupancy"] is None

    def test_string_path(self, basic_metrics_csv: Path) -> None:
        r = compute_headcount_summary(str(basic_metrics_csv))
        assert r["frame_count"] == 5


# ---------------------------------------------------------------------------
# generate_forecast_projection
# ---------------------------------------------------------------------------


class TestGenerateForecastProjection:

    def test_returns_3_rows_by_default(self) -> None:
        hc = {
            "current_occupancy": 10.0,
            "total_inflow": None,
            "total_outflow": None,
            "frame_count": 50,
        }
        rows, method = generate_forecast_projection(hc)
        assert len(rows) == 3
        assert method == "projection"

    def test_10min_intervals(self) -> None:
        hc = {"current_occupancy": 5.0, "total_inflow": None, "total_outflow": None, "frame_count": 10}
        rows, _ = generate_forecast_projection(hc)
        offsets = [int(r["t_offset_min"]) for r in rows]
        assert offsets == [10, 20, 30]

    def test_include_now_adds_4_row_demo_table(self) -> None:
        hc = {"current_occupancy": 5.0, "total_inflow": None, "total_outflow": None, "frame_count": 10}
        rows, method = generate_forecast_projection(hc, include_now=True)
        assert method == "projection"
        assert len(rows) == 4
        offsets = [int(r["t_offset_min"]) for r in rows]
        assert offsets == [0, 10, 20, 30]
        assert rows[0]["predicted_occupancy"] == "5.00"

    def test_each_row_has_required_keys(self) -> None:
        hc = {"current_occupancy": 5.0, "total_inflow": None, "total_outflow": None, "frame_count": 10}
        rows, _ = generate_forecast_projection(hc)
        for row in rows:
            assert "t_offset_min" in row
            assert "predicted_occupancy" in row
            assert "state" in row

    def test_all_rows_json_safe(self) -> None:
        hc = {"current_occupancy": 5.0, "total_inflow": None, "total_outflow": None, "frame_count": 10}
        rows, method = generate_forecast_projection(hc)
        text = json.dumps({"rows": rows, "method": method})
        assert isinstance(json.loads(text), dict)

    def test_occupancy_never_negative(self) -> None:
        hc = {
            "current_occupancy": 2.0,
            "total_inflow": 0.0,
            "total_outflow": 100.0,
            "frame_count": 50,
        }
        rows, _ = generate_forecast_projection(hc)
        for row in rows:
            assert float(row["predicted_occupancy"]) >= 0.0

    def test_state_badges_valid(self) -> None:
        hc = {"current_occupancy": 5.0, "total_inflow": None, "total_outflow": None, "frame_count": 10}
        rows, _ = generate_forecast_projection(hc)
        valid_states = {"Low", "Moderate", "High", "Critical", "N/A"}
        for row in rows:
            assert row["state"] in valid_states

    def test_with_inflow_outflow_rates(self) -> None:
        hc = {
            "current_occupancy": 10.0,
            "total_inflow": 50.0,
            "total_outflow": 20.0,
            "frame_count": 100,  # ~20s at 5fps
        }
        rows, method = generate_forecast_projection(hc)
        assert method == "projection"
        # Positive net flow → occupancy should increase
        assert float(rows[-1]["predicted_occupancy"]) > 10.0

    def test_custom_horizon(self) -> None:
        hc = {"current_occupancy": 5.0, "total_inflow": None, "total_outflow": None, "frame_count": 10}
        rows, _ = generate_forecast_projection(hc, horizon_steps=6, step_seconds=600)
        assert len(rows) == 6
        offsets = [int(r["t_offset_min"]) for r in rows]
        assert offsets == [10, 20, 30, 40, 50, 60]

    def test_resample_from_existing_rows(self) -> None:
        """When existing forecast rows are present and sufficient, method should be 'ml'."""
        existing = [
            {"horizon_step": str(i + 1), "occupancy_pred": str(5 + i * 2), "bin_seconds": "60"}
            for i in range(20)
        ]
        hc = {"current_occupancy": 5.0, "total_inflow": None, "total_outflow": None, "frame_count": 50}
        rows, method = generate_forecast_projection(
            hc, existing_forecast_rows=existing
        )
        assert method == "ml"
        assert len(rows) == 3
        offsets = [int(r["t_offset_min"]) for r in rows]
        assert offsets == [10, 20, 30]

    def test_include_now_works_with_resampled_ml_rows(self) -> None:
        existing = [
            {"horizon_step": str(i + 1), "occupancy_pred": str(5 + i * 2), "bin_seconds": "60"}
            for i in range(20)
        ]
        hc = {"current_occupancy": 5.0, "total_inflow": None, "total_outflow": None, "frame_count": 50}
        rows, method = generate_forecast_projection(hc, existing_forecast_rows=existing, include_now=True)
        assert method == "ml"
        assert len(rows) == 4
        offsets = [int(r["t_offset_min"]) for r in rows]
        assert offsets == [0, 10, 20, 30]

    def test_fallback_when_insufficient_existing_rows(self) -> None:
        """With only 1 existing row, should fallback to projection."""
        existing = [{"horizon_step": "1", "occupancy_pred": "5"}]
        hc = {"current_occupancy": 5.0, "total_inflow": None, "total_outflow": None, "frame_count": 10}
        rows, method = generate_forecast_projection(hc, existing_forecast_rows=existing)
        assert method == "projection"
        assert len(rows) == 3


# ---------------------------------------------------------------------------
# build_last_run_payload — new fields
# ---------------------------------------------------------------------------


class TestBuildLastRunPayloadP18:

    def test_contains_new_fields(self) -> None:
        payload = build_last_run_payload(
            output_dir="/tmp/test",
            preview_path="",
            preview_mime="video/mp4",
            outputs_manifest=[],
            headcount_now="10",
            forecast_next="12",
            forecast_busy="15",
            forecast_relief="8",
            metrics_csv="N/A",
            forecast_csv="N/A",
            report_md="N/A",
            preview_mp4="N/A",
            config_path="/tmp/cfg.yaml",
            run_id="test_001",
            headcount_summary={"current_occupancy": 10, "peak_occupancy": 15},
            forecast_30min_rows=[
                {"t_offset_min": "30", "predicted_occupancy": "12.00", "state": "Moderate"},
            ],
            prediction_method="projection",
        )
        assert payload["headcount_summary"] == {"current_occupancy": 10, "peak_occupancy": 15}
        assert len(payload["forecast_30min_rows"]) == 1  # type: ignore[arg-type]
        assert payload["prediction_method"] == "projection"

    def test_defaults_empty(self) -> None:
        payload = build_last_run_payload(
            output_dir="",
            preview_path="",
            preview_mime="",
            outputs_manifest=[],
            headcount_now="N/A",
            forecast_next="N/A",
            forecast_busy="N/A",
            forecast_relief="N/A",
            metrics_csv="N/A",
            forecast_csv="N/A",
            report_md="N/A",
            preview_mp4="N/A",
            config_path="",
            run_id="",
        )
        assert payload["headcount_summary"] == {}
        assert payload["forecast_30min_rows"] == []
        assert payload["prediction_method"] == ""

    def test_json_serialisable(self) -> None:
        payload = build_last_run_payload(
            output_dir="",
            preview_path="",
            preview_mime="",
            outputs_manifest=[],
            headcount_now="5",
            forecast_next="6",
            forecast_busy="8",
            forecast_relief="4",
            metrics_csv="N/A",
            forecast_csv="N/A",
            report_md="N/A",
            preview_mp4="N/A",
            config_path="",
            run_id="x",
            headcount_summary={"peak_occupancy": 10},
            forecast_30min_rows=[{"t_offset_min": "30", "predicted_occupancy": "10.00", "state": "Moderate"}],
            prediction_method="ml",
        )
        text = json.dumps(payload)
        assert isinstance(json.loads(text), dict)


# --- test_ui_preview.py ---

# ---------------------------------------------------------------------------
# detect_video_mime
# ---------------------------------------------------------------------------


class TestDetectVideoMime:

    def test_mp4(self) -> None:
        assert detect_video_mime("clip.mp4") == "video/mp4"


    def test_mov(self) -> None:
        assert detect_video_mime("clip.mov") == "video/quicktime"

    def test_webm(self) -> None:
        assert detect_video_mime("clip.webm") == "video/webm"

    def test_avi(self) -> None:
        assert detect_video_mime("clip.avi") == "video/x-msvideo"


    def test_unknown_falls_back(self) -> None:
        assert detect_video_mime("clip.flv") == "video/mp4"

    def test_uppercase_extension(self) -> None:
        assert detect_video_mime("clip.MP4") == "video/mp4"

    def test_path_object(self) -> None:
        assert detect_video_mime(Path("/tmp/clip.webm")) == "video/webm"


# ---------------------------------------------------------------------------
# sanitise_display_path
# ---------------------------------------------------------------------------


class TestSanitiseDisplayPath:

    def test_relative_under_repo(self, tmp_path: Path) -> None:
        video = tmp_path / "data" / "raw_videos" / "clip.mp4"
        video.parent.mkdir(parents=True)
        video.touch()
        result = sanitise_display_path(str(video), str(tmp_path))
        assert result == "data/raw_videos/clip.mp4"

    def test_outside_repo_returns_basename(self, tmp_path: Path) -> None:
        video = Path("/some/other/place/clip.mp4")
        result = sanitise_display_path(str(video), str(tmp_path))
        assert result == "clip.mp4"

    def test_path_objects(self, tmp_path: Path) -> None:
        video = tmp_path / "uploads" / "v.mov"
        result = sanitise_display_path(video, tmp_path)
        assert result == "uploads/v.mov"

    def test_same_as_repo_root(self, tmp_path: Path) -> None:
        result = sanitise_display_path(str(tmp_path), str(tmp_path))
        assert result == "."


# ---------------------------------------------------------------------------
# uploaded_video_preview_meta
# ---------------------------------------------------------------------------


class TestUploadedVideoPreviewMeta:

    def test_existing_file(self, tmp_path: Path) -> None:
        video = tmp_path / "data" / "clip.mp4"
        video.parent.mkdir(parents=True)
        video.write_bytes(b"\x00" * 5_000_000)  # 5 MB
        meta = {"size_bytes": 5_000_000, "ext": ".mp4"}
        result = uploaded_video_preview_meta(str(video), meta, str(tmp_path))

        assert result["exists"] == "yes"
        assert result["mime"] == "video/mp4"
        assert result["filename"] == "clip.mp4"
        assert "5.0 MB" in result["size_human"]
        assert result["display_path"] == "data/clip.mp4"
        assert result["extension"] == ".mp4"

    def test_missing_file(self, tmp_path: Path) -> None:
        result = uploaded_video_preview_meta(
            str(tmp_path / "missing.webm"), None, str(tmp_path)
        )
        assert result["exists"] == "no"
        assert result["mime"] == "video/webm"
        assert result["size_human"] == "0 B"
        assert result["filename"] == "missing.webm"

    def test_json_serialisable(self, tmp_path: Path) -> None:
        video = tmp_path / "v.mov"
        video.write_bytes(b"\x00" * 1500)
        result = uploaded_video_preview_meta(str(video), None, str(tmp_path))
        text = json.dumps(result)
        assert isinstance(json.loads(text), dict)

    def test_meta_overrides_size(self, tmp_path: Path) -> None:
        video = tmp_path / "v.mp4"
        video.write_bytes(b"\x00" * 100)  # actual 100 bytes
        meta = {"size_bytes": 2_000_000, "ext": ".mp4"}
        result = uploaded_video_preview_meta(str(video), meta, str(tmp_path))
        assert "2.0 MB" in result["size_human"]

    def test_small_file_kb(self, tmp_path: Path) -> None:
        video = tmp_path / "v.mp4"
        video.write_bytes(b"\x00" * 50_000)
        result = uploaded_video_preview_meta(str(video), None, str(tmp_path))
        assert "KB" in result["size_human"]

    def test_tiny_file_bytes(self, tmp_path: Path) -> None:
        video = tmp_path / "v.mp4"
        video.write_bytes(b"\x00" * 500)
        result = uploaded_video_preview_meta(str(video), None, str(tmp_path))
        assert "500 B" == result["size_human"]

    def test_required_keys_present(self, tmp_path: Path) -> None:
        video = tmp_path / "v.mp4"
        video.write_bytes(b"\x00")
        result = uploaded_video_preview_meta(str(video), None, str(tmp_path))
        expected = {"display_path", "exists", "mime", "size_human", "extension", "filename"}
        assert expected == set(result.keys())
