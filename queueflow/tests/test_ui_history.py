"""Tests for P16.16 — Run History + Compare + Cleanup helpers."""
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
    safe_delete_output_dir,
    write_history_entry,
)


# ---------------------------------------------------------------------------
# Fixtures
# ---------------------------------------------------------------------------


def _make_repo(tmp_path: Path) -> Path:
    """Set up a minimal repo-like directory structure."""
    (tmp_path / "data" / "processed" / "ui_history").mkdir(parents=True, exist_ok=True)
    (tmp_path / "data" / "processed").mkdir(parents=True, exist_ok=True)
    (tmp_path / "data" / "raw_videos" / "runtime_uploads").mkdir(parents=True, exist_ok=True)
    return tmp_path


def _sample_entry(run_id: str = "20260222_120000", clip: str = "demo") -> dict[str, str]:
    return build_history_entry(
        run_id=run_id,
        config_path=f"/repo/configs/runtime_uploads/on_location_{run_id}.yaml",
        output_dir=f"/repo/data/processed/on_location_{run_id}",
        clip_name=clip,
        outcome={
            "headcount_now": "5.00",
            "forecast_next": "7.50",
            "forecast_busy": "12.00",
            "forecast_relief": "3.00",
        },
        forecast_summary={
            "peak_occupancy": "15.20",
            "peak_state": "High",
            "time_to_peak": "30 min",
        },
    )


# ---------------------------------------------------------------------------
# read_history_index
# ---------------------------------------------------------------------------


class TestReadHistoryIndex:
    def test_empty_when_file_missing(self, tmp_path: Path) -> None:
        repo = _make_repo(tmp_path)
        assert read_history_index(repo) == []

    def test_reads_valid_json(self, tmp_path: Path) -> None:
        repo = _make_repo(tmp_path)
        hp = repo / "data" / "processed" / "ui_history" / "history.json"
        hp.write_text(json.dumps([{"run_id": "a"}]), encoding="utf-8")
        result = read_history_index(repo)
        assert len(result) == 1
        assert result[0]["run_id"] == "a"

    def test_returns_empty_on_malformed_json(self, tmp_path: Path) -> None:
        repo = _make_repo(tmp_path)
        hp = repo / "data" / "processed" / "ui_history" / "history.json"
        hp.write_text("NOT JSON", encoding="utf-8")
        assert read_history_index(repo) == []

    def test_returns_empty_when_json_is_dict(self, tmp_path: Path) -> None:
        repo = _make_repo(tmp_path)
        hp = repo / "data" / "processed" / "ui_history" / "history.json"
        hp.write_text('{"key": "val"}', encoding="utf-8")
        assert read_history_index(repo) == []


# ---------------------------------------------------------------------------
# write_history_entry
# ---------------------------------------------------------------------------


class TestWriteHistoryEntry:
    def test_creates_file_when_missing(self, tmp_path: Path) -> None:
        repo = _make_repo(tmp_path)
        entry = _sample_entry()
        result = write_history_entry(repo, entry)
        assert len(result) == 1
        assert result[0]["run_id"] == "20260222_120000"
        hp = repo / "data" / "processed" / "ui_history" / "history.json"
        assert hp.exists()

    def test_newest_first(self, tmp_path: Path) -> None:
        repo = _make_repo(tmp_path)
        write_history_entry(repo, _sample_entry("A"))
        result = write_history_entry(repo, _sample_entry("B"))
        assert result[0]["run_id"] == "B"
        assert result[1]["run_id"] == "A"

    def test_max_entries_limits(self, tmp_path: Path) -> None:
        repo = _make_repo(tmp_path)
        for i in range(5):
            write_history_entry(repo, _sample_entry(f"run_{i}"), max_entries=3)
        result = read_history_index(repo)
        assert len(result) == 3
        assert result[0]["run_id"] == "run_4"

    def test_replaces_duplicate_run_id(self, tmp_path: Path) -> None:
        repo = _make_repo(tmp_path)
        write_history_entry(repo, _sample_entry("same"))
        write_history_entry(repo, _sample_entry("same"))
        result = read_history_index(repo)
        assert len(result) == 1


# ---------------------------------------------------------------------------
# build_history_entry
# ---------------------------------------------------------------------------


class TestBuildHistoryEntry:
    def test_has_required_keys(self) -> None:
        e = _sample_entry()
        for key in ("run_id", "timestamp", "clip_name", "config_path",
                     "output_dir", "backend", "headcount_now", "forecast_next",
                     "peak_occupancy", "peak_state", "time_to_peak"):
            assert key in e

    def test_default_backend(self) -> None:
        e = _sample_entry()
        assert e["backend"] == "ultralytics"

    def test_metrics_from_outcome(self) -> None:
        e = _sample_entry()
        assert e["headcount_now"] == "5.00"
        assert e["peak_occupancy"] == "15.20"


# ---------------------------------------------------------------------------
# safe_delete_output_dir
# ---------------------------------------------------------------------------


class TestSafeDeleteOutputDir:
    def test_deletes_inside_data_processed(self, tmp_path: Path) -> None:
        repo = _make_repo(tmp_path)
        target = repo / "data" / "processed" / "on_location_test"
        target.mkdir(parents=True)
        (target / "file.txt").write_text("x", encoding="utf-8")
        ok, msg = safe_delete_output_dir(target, repo_root=repo)
        assert ok
        assert not target.exists()

    def test_deletes_inside_runtime_uploads(self, tmp_path: Path) -> None:
        repo = _make_repo(tmp_path)
        target = repo / "data" / "raw_videos" / "runtime_uploads" / "20260222" / "uid"
        target.mkdir(parents=True)
        (target / "v.mp4").write_text("x", encoding="utf-8")
        ok, msg = safe_delete_output_dir(target, repo_root=repo)
        assert ok
        assert not target.exists()

    def test_refuses_outside_safe_bases(self, tmp_path: Path) -> None:
        repo = _make_repo(tmp_path)
        target = repo / "src" / "evil"
        target.mkdir(parents=True)
        ok, msg = safe_delete_output_dir(target, repo_root=repo)
        assert not ok
        assert "Refusing" in msg
        assert target.exists()

    def test_refuses_repo_root(self, tmp_path: Path) -> None:
        repo = _make_repo(tmp_path)
        ok, msg = safe_delete_output_dir(repo, repo_root=repo)
        assert not ok

    def test_refuses_base_dir_itself(self, tmp_path: Path) -> None:
        repo = _make_repo(tmp_path)
        target = repo / "data" / "processed"
        ok, msg = safe_delete_output_dir(target, repo_root=repo)
        assert not ok
        assert "base directory" in msg

    def test_nonexistent_path(self, tmp_path: Path) -> None:
        repo = _make_repo(tmp_path)
        target = repo / "data" / "processed" / "nope"
        ok, msg = safe_delete_output_dir(target, repo_root=repo)
        assert not ok
        assert "does not exist" in msg

    def test_refuses_path_outside_repo(self, tmp_path: Path) -> None:
        repo = _make_repo(tmp_path)
        outside = tmp_path.parent / "outside"
        outside.mkdir(exist_ok=True)
        ok, msg = safe_delete_output_dir(outside, repo_root=repo)
        assert not ok


# ---------------------------------------------------------------------------
# delete_history_entry
# ---------------------------------------------------------------------------


class TestDeleteHistoryEntry:
    def test_removes_from_index(self, tmp_path: Path) -> None:
        repo = _make_repo(tmp_path)
        write_history_entry(repo, _sample_entry("A"))
        write_history_entry(repo, _sample_entry("B"))
        ok, msg = delete_history_entry(repo, "A")
        assert ok
        remaining = read_history_index(repo)
        assert len(remaining) == 1
        assert remaining[0]["run_id"] == "B"

    def test_missing_run_id(self, tmp_path: Path) -> None:
        repo = _make_repo(tmp_path)
        ok, msg = delete_history_entry(repo, "ghost")
        assert not ok

    def test_also_delete_outputs(self, tmp_path: Path) -> None:
        repo = _make_repo(tmp_path)
        out_dir = repo / "data" / "processed" / "on_location_X"
        out_dir.mkdir(parents=True)
        (out_dir / "f.csv").write_text("a", encoding="utf-8")
        entry = _sample_entry("X")
        entry["output_dir"] = str(out_dir)
        write_history_entry(repo, entry)
        ok, msg = delete_history_entry(repo, "X", also_delete_outputs=True)
        assert ok
        assert not out_dir.exists()

    def test_refuses_unsafe_output_delete(self, tmp_path: Path) -> None:
        repo = _make_repo(tmp_path)
        evil_dir = repo / "src" / "evil_output"
        evil_dir.mkdir(parents=True)
        entry = _sample_entry("evil")
        entry["output_dir"] = str(evil_dir)
        write_history_entry(repo, entry)
        ok, msg = delete_history_entry(repo, "evil", also_delete_outputs=True)
        assert not ok
        assert evil_dir.exists()  # must NOT be deleted


# ---------------------------------------------------------------------------
# prune_history
# ---------------------------------------------------------------------------


class TestPruneHistory:
    def test_noop_when_under_limit(self, tmp_path: Path) -> None:
        repo = _make_repo(tmp_path)
        write_history_entry(repo, _sample_entry("A"))
        count, msgs = prune_history(repo, keep=5)
        assert count == 0

    def test_prunes_oldest(self, tmp_path: Path) -> None:
        repo = _make_repo(tmp_path)
        for i in range(5):
            write_history_entry(repo, _sample_entry(f"run_{i}"), max_entries=10)
        count, msgs = prune_history(repo, keep=2)
        assert count == 3
        remaining = read_history_index(repo)
        assert len(remaining) == 2
        # newest two
        assert remaining[0]["run_id"] == "run_4"
        assert remaining[1]["run_id"] == "run_3"

    def test_prune_also_deletes_outputs(self, tmp_path: Path) -> None:
        repo = _make_repo(tmp_path)
        for i in range(3):
            out = repo / "data" / "processed" / f"on_location_run_{i}"
            out.mkdir(parents=True)
            (out / "f.txt").write_text("x", encoding="utf-8")
            entry = _sample_entry(f"run_{i}")
            entry["output_dir"] = str(out)
            write_history_entry(repo, entry, max_entries=10)
        count, msgs = prune_history(repo, keep=1, also_delete_outputs=True)
        assert count == 2
        # Oldest two output dirs should be gone
        assert not (repo / "data" / "processed" / "on_location_run_0").exists()
        assert not (repo / "data" / "processed" / "on_location_run_1").exists()
        # Newest kept
        remaining = read_history_index(repo)
        assert len(remaining) == 1
        assert remaining[0]["run_id"] == "run_2"


# ---------------------------------------------------------------------------
# load_run_from_history
# ---------------------------------------------------------------------------


class TestLoadRunFromHistory:
    def test_returns_last_run_payload(self, tmp_path: Path) -> None:
        repo = _make_repo(tmp_path)
        entry = _sample_entry()
        result = load_run_from_history(repo, entry)
        assert isinstance(result, dict)
        assert result["run_id"] == "20260222_120000"
        assert result["headcount_now"] == "5.00"

    def test_loads_forecast_from_disk(self, tmp_path: Path) -> None:
        repo = _make_repo(tmp_path)
        out_dir = repo / "data" / "processed" / "on_location_test"
        out_dir.mkdir(parents=True)
        fc = out_dir / "forecast_demo.csv"
        fc.write_text(
            "horizon_step,occupancy_pred\n1,8.0\n2,12.0\n",
            encoding="utf-8",
        )
        entry = _sample_entry("test")
        entry["output_dir"] = str(out_dir)
        result = load_run_from_history(repo, entry)
        assert len(result["forecast_rows"]) == 2  # type: ignore[arg-type]

    def test_handles_missing_output_dir(self, tmp_path: Path) -> None:
        repo = _make_repo(tmp_path)
        entry = _sample_entry()
        entry["output_dir"] = str(tmp_path / "nope")
        result = load_run_from_history(repo, entry)
        assert result["forecast_rows"] == []
        assert result["outputs_manifest"] == []
