"""P16.24 — Tests for artefact discovery helpers + 30-min forecast enforcement.

Covers:
- discover_metrics_csv: finds metrics, prefers solutions, excludes binned
- discover_forecast_csv: finds forecast or returns reason
- discover_report: finds report markdown
- discover_recommendations: finds JSON or CSV
- output_dir_file_listing: returns sorted filenames
- create_runtime_config_from_template enforces forecast_bin_seconds=1800
- compute_headcount_summary from synthetic metrics CSV
- generate_forecast_projection always returns exactly 4 rows
"""

from __future__ import annotations

import csv
import sys
from pathlib import Path

import pytest
import yaml

# Ensure src is importable
REPO_ROOT = Path(__file__).resolve().parents[1]
SRC_DIR = REPO_ROOT / "src"
if str(SRC_DIR) not in sys.path:
    sys.path.insert(0, str(SRC_DIR))

from ui.workflow import (
    DiscoveredArtefact,
    compute_headcount_summary,
    create_runtime_config_from_template,
    discover_forecast_csv,
    discover_metrics_csv,
    discover_recommendations,
    discover_report,
    generate_forecast_projection,
    output_dir_file_listing,
)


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
# discover_recommendations
# =====================================================================


class TestDiscoverRecommendations:
    """Tests for discover_recommendations()."""

    def test_no_files(self, tmp_path):
        result = discover_recommendations(tmp_path)
        assert result.path is None

    def test_finds_json(self, tmp_path):
        f = tmp_path / "recommendations_vid1.json"
        f.write_text('{"events": []}\n')
        result = discover_recommendations(tmp_path)
        assert result.path is not None
        assert result.path.suffix == ".json"

    def test_finds_csv_fallback(self, tmp_path):
        f = tmp_path / "recommendations_vid1.csv"
        f.write_text("action\nopen_counter\n")
        result = discover_recommendations(tmp_path)
        assert result.path is not None
        assert result.path.suffix == ".csv"

    def test_prefers_json_over_csv(self, tmp_path):
        (tmp_path / "recommendations_vid1.json").write_text('{}')
        (tmp_path / "recommendations_vid1.csv").write_text("a\n1\n")
        result = discover_recommendations(tmp_path)
        assert result.path is not None
        assert result.path.suffix == ".json"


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
    """Verify create_runtime_config_from_template sets forecast_bin_seconds=1800."""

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

    def test_forecast_bin_seconds_is_1800(self, tmp_path):
        tmpl = self._make_template(tmp_path)
        vid = self._make_video(tmp_path)
        result = create_runtime_config_from_template(
            tmp_path,
            template_config=tmpl,
            uploaded_video_path=vid,
            run_id="test_001",
        )
        cfg = yaml.safe_load(result.read_text(encoding="utf-8"))
        assert cfg["forecast_bin_seconds"] == 1800

    def test_forecast_horizon_seconds_default(self, tmp_path):
        tmpl = self._make_template(tmp_path)
        vid = self._make_video(tmp_path)
        result = create_runtime_config_from_template(
            tmp_path,
            template_config=tmpl,
            uploaded_video_path=vid,
        )
        cfg = yaml.safe_load(result.read_text(encoding="utf-8"))
        assert cfg.get("forecast_horizon_seconds", 7200) == 7200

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


# =====================================================================
# generate_forecast_projection — always 4 rows
# =====================================================================


class TestForecastProjectionAlways4Rows:
    """Verify generate_forecast_projection always produces exactly 4 rows."""

    def test_projection_from_empty_headcount(self):
        hc = {"current_occupancy": None, "total_inflow": None, "total_outflow": None, "frame_count": 0}
        rows, method = generate_forecast_projection(hc, horizon_steps=4, step_seconds=1800)
        assert len(rows) == 4
        assert method == "projection"

    def test_projection_from_simple_headcount(self):
        hc = {
            "current_occupancy": 10.0,
            "total_inflow": 5.0,
            "total_outflow": 3.0,
            "frame_count": 100,
        }
        rows, method = generate_forecast_projection(hc, horizon_steps=4, step_seconds=1800)
        assert len(rows) == 4
        assert method == "projection"
        # Check offsets are 30, 60, 90, 120
        offsets = [int(r["t_offset_min"]) for r in rows]
        assert offsets == [30, 60, 90, 120]

    def test_each_row_has_required_keys(self):
        hc = {"current_occupancy": 5.0, "total_inflow": None, "total_outflow": None, "frame_count": 50}
        rows, _ = generate_forecast_projection(hc, horizon_steps=4, step_seconds=1800)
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
            hc, horizon_steps=4, step_seconds=1800, existing_forecast_rows=existing,
        )
        assert len(rows) == 4
        assert method == "ml"

    def test_fallback_when_existing_rows_empty(self):
        hc = {"current_occupancy": 10.0, "total_inflow": None, "total_outflow": None, "frame_count": 50}
        rows, method = generate_forecast_projection(
            hc, horizon_steps=4, step_seconds=1800, existing_forecast_rows=[],
        )
        assert len(rows) == 4
        assert method == "projection"
