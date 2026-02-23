"""Tests for P16.20 — Enriched Run History entries, repo-relative paths,
Compare table fields, and JSON safety of embedded summaries."""
from __future__ import annotations

import json
from pathlib import Path

import pytest

from src.ui.workflow import (
    build_history_entry,
    delete_history_entry,
    load_run_from_history,
    prune_history,
    read_history_index,
    write_history_entry,
)


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------


def _make_repo(tmp_path: Path) -> Path:
    (tmp_path / "data" / "processed" / "ui_history").mkdir(parents=True, exist_ok=True)
    (tmp_path / "data" / "raw_videos" / "runtime_uploads").mkdir(parents=True, exist_ok=True)
    return tmp_path


_OUTCOME: dict[str, str] = {
    "headcount_now": "8.00",
    "forecast_next": "10.50",
    "forecast_busy": "14.00",
    "forecast_relief": "4.00",
}

_FC_SUMMARY: dict[str, str] = {
    "peak_occupancy": "18.30",
    "peak_state": "High",
    "time_to_peak": "45 min",
}

_HC_SUMMARY: dict[str, object] = {
    "current_occupancy": 8,
    "avg_occupancy": 6.5,
    "peak_occupancy": 12,
    "inflow": 20,
    "outflow": 12,
    "net_flow": 8,
}

_FC30_ROWS: list[dict[str, str]] = [
    {"time": "+30 min", "occupancy_pred": "9.0"},
    {"time": "+60 min", "occupancy_pred": "11.0"},
    {"time": "+90 min", "occupancy_pred": "13.5"},
    {"time": "+120 min", "occupancy_pred": "10.0"},
]


def _enriched_entry(
    run_id: str = "20260301_100000",
    *,
    repo_root: Path | None = None,
    output_dir: str = "/repo/data/processed/on_location_test",
    config_path: str = "/repo/configs/runtime_uploads/on_location_test.yaml",
) -> dict[str, str]:
    return build_history_entry(
        run_id=run_id,
        config_path=config_path,
        output_dir=output_dir,
        clip_name="demo_clip",
        outcome=_OUTCOME,
        forecast_summary=_FC_SUMMARY,
        repo_root=repo_root,
        headcount_summary=_HC_SUMMARY,
        prediction_method="projection",
        forecast_30min_rows=_FC30_ROWS,
    )


# ---------------------------------------------------------------------------
# P16.20 enriched keys
# ---------------------------------------------------------------------------


class TestEnrichedKeys:
    """build_history_entry must include P16.18 enrichment fields."""

    def test_prediction_method_present(self) -> None:
        e = _enriched_entry()
        assert e["prediction_method"] == "projection"

    def test_headcount_summary_json_present(self) -> None:
        e = _enriched_entry()
        assert "headcount_summary_json" in e
        parsed = json.loads(e["headcount_summary_json"])
        assert parsed["avg_occupancy"] == 6.5

    def test_forecast_30min_json_present(self) -> None:
        e = _enriched_entry()
        assert "forecast_30min_json" in e
        parsed = json.loads(e["forecast_30min_json"])
        assert len(parsed) == 4
        assert parsed[0]["time"] == "+30 min"

    def test_original_keys_still_present(self) -> None:
        e = _enriched_entry()
        for key in ("run_id", "timestamp", "clip_name", "config_path",
                     "output_dir", "backend", "headcount_now", "forecast_next",
                     "peak_occupancy", "peak_state", "time_to_peak"):
            assert key in e

    def test_headcount_now_value(self) -> None:
        e = _enriched_entry()
        assert e["headcount_now"] == "8.00"

    def test_no_headcount_summary_when_none(self) -> None:
        e = build_history_entry(
            run_id="x",
            config_path="/c",
            output_dir="/o",
            clip_name="c",
            outcome=_OUTCOME,
            forecast_summary=_FC_SUMMARY,
        )
        assert "headcount_summary_json" not in e

    def test_no_forecast_30min_when_empty(self) -> None:
        e = build_history_entry(
            run_id="x",
            config_path="/c",
            output_dir="/o",
            clip_name="c",
            outcome=_OUTCOME,
            forecast_summary=_FC_SUMMARY,
            forecast_30min_rows=[],
        )
        assert "forecast_30min_json" not in e

    def test_prediction_method_defaults_empty(self) -> None:
        e = build_history_entry(
            run_id="x",
            config_path="/c",
            output_dir="/o",
            clip_name="c",
            outcome=_OUTCOME,
            forecast_summary=_FC_SUMMARY,
        )
        assert e["prediction_method"] == ""


# ---------------------------------------------------------------------------
# Repo-relative output_dir / config_path
# ---------------------------------------------------------------------------


class TestRepoRelativePaths:
    """When repo_root is provided, paths are stored as relative POSIX."""

    def test_output_dir_becomes_relative(self, tmp_path: Path) -> None:
        repo = tmp_path / "myrepo"
        repo.mkdir()
        out = repo / "data" / "processed" / "run1"
        out.mkdir(parents=True)
        e = _enriched_entry(
            repo_root=repo,
            output_dir=str(out),
            config_path=str(repo / "configs" / "test.yaml"),
        )
        assert e["output_dir"] == "data/processed/run1"
        assert e["config_path"] == "configs/test.yaml"

    def test_absolute_when_no_repo_root(self) -> None:
        e = _enriched_entry(
            output_dir="/abs/path/output",
            config_path="/abs/path/config.yaml",
        )
        assert e["output_dir"] == "/abs/path/output"
        assert e["config_path"] == "/abs/path/config.yaml"

    def test_relative_survives_json_roundtrip(self, tmp_path: Path) -> None:
        repo = _make_repo(tmp_path)
        out = repo / "data" / "processed" / "run_rt"
        out.mkdir(parents=True)
        e = _enriched_entry(
            repo_root=repo,
            output_dir=str(out),
            config_path=str(repo / "configs" / "rt.yaml"),
        )
        write_history_entry(repo, e)
        entries = read_history_index(repo)
        assert entries[0]["output_dir"] == "data/processed/run_rt"

    def test_fallback_when_path_outside_repo(self, tmp_path: Path) -> None:
        repo = tmp_path / "myrepo"
        repo.mkdir()
        outside = tmp_path / "other" / "output"
        outside.mkdir(parents=True)
        e = _enriched_entry(
            repo_root=repo,
            output_dir=str(outside),
        )
        # Cannot make relative → kept as-is (absolute)
        assert Path(e["output_dir"]).is_absolute()


# ---------------------------------------------------------------------------
# load_run_from_history — P16.18 field propagation
# ---------------------------------------------------------------------------


class TestLoadRunHistoryEnriched:
    """load_run_from_history must propagate P16.18 enrichment fields."""

    def test_headcount_summary_restored(self, tmp_path: Path) -> None:
        repo = _make_repo(tmp_path)
        e = _enriched_entry()
        result = load_run_from_history(repo, e)
        hc = result.get("headcount_summary")
        assert isinstance(hc, dict)
        assert hc["avg_occupancy"] == 6.5

    def test_forecast_30min_rows_restored(self, tmp_path: Path) -> None:
        repo = _make_repo(tmp_path)
        e = _enriched_entry()
        result = load_run_from_history(repo, e)
        fc30 = result.get("forecast_30min_rows")
        assert isinstance(fc30, list)
        assert len(fc30) == 4

    def test_prediction_method_restored(self, tmp_path: Path) -> None:
        repo = _make_repo(tmp_path)
        e = _enriched_entry()
        result = load_run_from_history(repo, e)
        assert result["prediction_method"] == "projection"

    def test_graceful_when_no_enrichment(self, tmp_path: Path) -> None:
        """Old history entries without P16.18 fields should still load."""
        repo = _make_repo(tmp_path)
        e = build_history_entry(
            run_id="old",
            config_path="/c",
            output_dir="/o",
            clip_name="c",
            outcome=_OUTCOME,
            forecast_summary=_FC_SUMMARY,
        )
        result = load_run_from_history(repo, e)
        assert result["headcount_summary"] == {}
        assert result["forecast_30min_rows"] == []
        assert result["prediction_method"] == ""

    def test_relative_output_dir_resolved(self, tmp_path: Path) -> None:
        """Relative output_dir from history is resolved to absolute via repo_root."""
        repo = _make_repo(tmp_path)
        out = repo / "data" / "processed" / "run_rel"
        out.mkdir(parents=True)
        (out / "dummy.txt").write_text("x", encoding="utf-8")
        e = _enriched_entry(
            repo_root=repo,
            output_dir=str(out),
        )
        # output_dir is now relative
        assert not Path(e["output_dir"]).is_absolute()
        result = load_run_from_history(repo, e)
        # Should be resolved back to absolute
        assert Path(str(result["output_dir"])).is_absolute()


# ---------------------------------------------------------------------------
# delete_history_entry — relative path resolution
# ---------------------------------------------------------------------------


class TestDeleteWithRelativePaths:
    def test_delete_outputs_with_relative_path(self, tmp_path: Path) -> None:
        repo = _make_repo(tmp_path)
        out = repo / "data" / "processed" / "on_location_rel"
        out.mkdir(parents=True)
        (out / "f.txt").write_text("data", encoding="utf-8")
        e = _enriched_entry(
            run_id="rel_del",
            repo_root=repo,
            output_dir=str(out),
        )
        assert e["output_dir"] == "data/processed/on_location_rel"
        write_history_entry(repo, e)
        ok, msg = delete_history_entry(repo, "rel_del", also_delete_outputs=True)
        assert ok
        assert not out.exists()


# ---------------------------------------------------------------------------
# JSON safety — embedded summaries survive roundtrip
# ---------------------------------------------------------------------------


class TestJsonSafety:
    def test_headcount_summary_survives_write_read(self, tmp_path: Path) -> None:
        repo = _make_repo(tmp_path)
        e = _enriched_entry()
        write_history_entry(repo, e)
        entries = read_history_index(repo)
        parsed = json.loads(entries[0]["headcount_summary_json"])
        assert parsed["current_occupancy"] == 8
        assert parsed["net_flow"] == 8

    def test_forecast_30min_survives_write_read(self, tmp_path: Path) -> None:
        repo = _make_repo(tmp_path)
        e = _enriched_entry()
        write_history_entry(repo, e)
        entries = read_history_index(repo)
        parsed = json.loads(entries[0]["forecast_30min_json"])
        assert len(parsed) == 4
        assert parsed[3]["time"] == "+120 min"

    def test_malformed_json_handled_gracefully(self, tmp_path: Path) -> None:
        repo = _make_repo(tmp_path)
        e = _enriched_entry()
        e["headcount_summary_json"] = "NOT VALID JSON"
        e["forecast_30min_json"] = "{broken"
        result = load_run_from_history(repo, e)
        assert result["headcount_summary"] == {}
        assert result["forecast_30min_rows"] == []


# ---------------------------------------------------------------------------
# prune_history with relative paths
# ---------------------------------------------------------------------------


class TestPruneRelativePaths:
    def test_prune_deletes_relative_output_dirs(self, tmp_path: Path) -> None:
        repo = _make_repo(tmp_path)
        for i in range(3):
            out = repo / "data" / "processed" / f"on_location_run_{i}"
            out.mkdir(parents=True)
            (out / "f.txt").write_text("x", encoding="utf-8")
            e = _enriched_entry(
                run_id=f"run_{i}",
                repo_root=repo,
                output_dir=str(out),
            )
            write_history_entry(repo, e, max_entries=10)
        count, msgs = prune_history(repo, keep=1, also_delete_outputs=True)
        assert count == 2
        remaining = read_history_index(repo)
        assert len(remaining) == 1
        assert remaining[0]["run_id"] == "run_2"
