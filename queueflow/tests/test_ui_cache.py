"""Tests for src/ui/cache.py — P16.15."""
from __future__ import annotations

import time
from pathlib import Path
from typing import Any
from unittest.mock import MagicMock, patch

import pytest

from src.ui.cache import (
    StepTimer,
    cached_build_manifest,
    cached_config_summary,
    cached_parse_forecast_table,
    cached_summarize_outcomes,
    load_detector_model,
)


# ---------------------------------------------------------------------------
# StepTimer
# ---------------------------------------------------------------------------


class TestStepTimer:
    """Unit tests for the StepTimer utility."""

    def test_empty_summary(self) -> None:
        t = StepTimer()
        s = t.summary()
        assert s["pipeline_total_ms"] == 0.0
        assert s["steps"] == []

    def test_single_step_records_name(self) -> None:
        t = StepTimer()
        t.start_total()
        with t.step("foo"):
            pass
        s = t.summary()
        assert len(s["steps"]) == 1
        assert s["steps"][0]["name"] == "foo"
        assert s["steps"][0]["ms"] >= 0

    def test_multiple_steps_recorded_in_order(self) -> None:
        t = StepTimer()
        t.start_total()
        with t.step("a"):
            pass
        with t.step("b"):
            pass
        with t.step("c"):
            pass
        names = [st["name"] for st in t.summary()["steps"]]
        assert names == ["a", "b", "c"]

    def test_total_ms_positive_after_sleep(self) -> None:
        t = StepTimer()
        t.start_total()
        with t.step("wait"):
            time.sleep(0.01)
        s = t.summary()
        assert s["pipeline_total_ms"] > 0
        assert s["steps"][0]["ms"] > 0

    def test_step_timing_reasonably_accurate(self) -> None:
        t = StepTimer()
        t.start_total()
        with t.step("sleep20"):
            time.sleep(0.02)
        ms = t.summary()["steps"][0]["ms"]
        # Should be at least ~15 ms, at most ~200 ms (CI variance)
        assert 10 < ms < 500

    def test_summary_pipeline_total_covers_all_steps(self) -> None:
        t = StepTimer()
        t.start_total()
        with t.step("s1"):
            time.sleep(0.005)
        with t.step("s2"):
            time.sleep(0.005)
        s = t.summary()
        step_sum = sum(st["ms"] for st in s["steps"])
        assert s["pipeline_total_ms"] >= step_sum * 0.8  # total >= ~80% of step sum

    def test_summary_values_are_rounded(self) -> None:
        t = StepTimer()
        t.start_total()
        with t.step("x"):
            time.sleep(0.001)
        s = t.summary()
        # ms should be a float with at most 1 decimal place
        ms_str = str(s["steps"][0]["ms"])
        if "." in ms_str:
            assert len(ms_str.split(".")[1]) <= 1

    def test_stop_total_without_start(self) -> None:
        t = StepTimer()
        assert t.stop_total() == 0.0


# ---------------------------------------------------------------------------
# Cached wrappers — verify they call through to workflow functions
# ---------------------------------------------------------------------------


class TestCachedParseForecasTable:
    """Verify cached_parse_forecast_table calls workflow.parse_forecast_table."""

    def test_calls_underlying(self, tmp_path: Path) -> None:
        csv_file = tmp_path / "fc.csv"
        csv_file.write_text(
            "horizon_step,occupancy_pred\n1,3.5\n2,4.0\n",
            encoding="utf-8",
        )
        rows = cached_parse_forecast_table(str(csv_file))
        assert len(rows) == 2
        assert rows[0]["horizon_step"] == "1"
        assert rows[1]["occupancy_pred"] == "4.0"

    def test_returns_empty_for_missing_file(self) -> None:
        rows = cached_parse_forecast_table("/nonexistent/file.csv")
        assert rows == []


class TestCachedSummarizeOutcomes:
    """Verify cached_summarize_outcomes calls workflow.summarize_outcomes."""

    def test_returns_dict(self, tmp_path: Path) -> None:
        cfg = tmp_path / "cfg.yaml"
        cfg.write_text("video_id: test\noutput_dir: out\n", encoding="utf-8")
        result = cached_summarize_outcomes(str(cfg))
        assert isinstance(result, dict)
        # Should contain standard keys
        assert "headcount_now" in result


class TestCachedConfigSummary:
    """Verify cached_config_summary calls workflow.config_runtime_summary."""

    def test_returns_dict(self, tmp_path: Path) -> None:
        cfg = tmp_path / "cfg.yaml"
        cfg.write_text("video_id: demo\noutput_dir: /tmp/out\n", encoding="utf-8")
        result = cached_config_summary(str(cfg))
        assert isinstance(result, dict)

    def test_missing_file(self) -> None:
        result = cached_config_summary("/no/such/file.yaml")
        assert isinstance(result, dict)


class TestCachedBuildManifest:
    """Verify cached_build_manifest calls workflow.build_outputs_manifest."""

    def test_empty_dir(self, tmp_path: Path) -> None:
        result = cached_build_manifest(str(tmp_path))
        assert isinstance(result, list)

    def test_with_files(self, tmp_path: Path) -> None:
        (tmp_path / "metrics.csv").write_text("a,b\n1,2\n", encoding="utf-8")
        result = cached_build_manifest(str(tmp_path))
        assert isinstance(result, list)
        # At least one entry found
        assert len(result) >= 1


# ---------------------------------------------------------------------------
# Model loader stub
# ---------------------------------------------------------------------------


class TestLoadDetectorModel:
    """Verify load_detector_model stub returns gracefully."""

    def test_graceful_error_on_missing_weights(self) -> None:
        result = load_detector_model("/nonexistent/yolov8n.pt", device="cpu")
        # Should return error dict rather than raising
        assert isinstance(result, dict)
        assert "error" in result

    def test_error_dict_contains_weights_and_device(self) -> None:
        result = load_detector_model("/no.pt", device="cuda:0", backend="ultralytics")
        assert result["weights"] == "/no.pt"
        assert result["device"] == "cuda:0"

    def test_with_mocked_yolo(self) -> None:
        """When YOLO is unavailable, function returns error dict gracefully.

        We verify the function signature accepts all parameters and
        handles import failures without raising.
        """
        result = load_detector_model(
            "/fake/model.pt", device="cpu", backend="ultralytics",
        )
        # Without ultralytics installed in test env, returns error dict
        assert isinstance(result, dict)
        assert "error" in result or "weights" in result


# ---------------------------------------------------------------------------
# Cache key stability (string paths)
# ---------------------------------------------------------------------------


class TestCacheKeyStability:
    """Verify that caching wrappers accept string paths (not Path objects)."""

    def test_parse_forecast_accepts_string(self, tmp_path: Path) -> None:
        csv = tmp_path / "f.csv"
        csv.write_text("horizon_step,occupancy_pred\n1,2\n", encoding="utf-8")
        # Must not raise
        _ = cached_parse_forecast_table(str(csv))

    def test_summarize_accepts_string(self, tmp_path: Path) -> None:
        cfg = tmp_path / "c.yaml"
        cfg.write_text("video_id: x\n", encoding="utf-8")
        _ = cached_summarize_outcomes(str(cfg))

    def test_config_summary_accepts_string(self, tmp_path: Path) -> None:
        cfg = tmp_path / "c.yaml"
        cfg.write_text("video_id: x\n", encoding="utf-8")
        _ = cached_config_summary(str(cfg))

    def test_build_manifest_accepts_string(self, tmp_path: Path) -> None:
        _ = cached_build_manifest(str(tmp_path))
