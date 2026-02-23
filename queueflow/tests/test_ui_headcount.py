"""Tests for P16.18 — Headcount summary + 30-min forecast projection."""
from __future__ import annotations

import csv
import json
from pathlib import Path

import pytest

from src.ui.workflow import (
    build_last_run_payload,
    compute_headcount_summary,
    generate_forecast_projection,
    queue_state_badge,
)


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

    def test_returns_4_rows_by_default(self) -> None:
        hc = {
            "current_occupancy": 10.0,
            "total_inflow": None,
            "total_outflow": None,
            "frame_count": 50,
        }
        rows, method = generate_forecast_projection(hc)
        assert len(rows) == 4
        assert method == "projection"

    def test_30min_intervals(self) -> None:
        hc = {"current_occupancy": 5.0, "total_inflow": None, "total_outflow": None, "frame_count": 10}
        rows, _ = generate_forecast_projection(hc)
        offsets = [int(r["t_offset_min"]) for r in rows]
        assert offsets == [30, 60, 90, 120]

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
        assert len(rows) == 4
        offsets = [int(r["t_offset_min"]) for r in rows]
        assert offsets == [30, 60, 90, 120]

    def test_fallback_when_insufficient_existing_rows(self) -> None:
        """With only 1 existing row, should fallback to projection."""
        existing = [{"horizon_step": "1", "occupancy_pred": "5"}]
        hc = {"current_occupancy": 5.0, "total_inflow": None, "total_outflow": None, "frame_count": 10}
        rows, method = generate_forecast_projection(hc, existing_forecast_rows=existing)
        assert method == "projection"
        assert len(rows) == 4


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
