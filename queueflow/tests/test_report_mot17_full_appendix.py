from __future__ import annotations

import importlib.util
import os
import sys
from pathlib import Path


def _load_report_module() -> object:
    root = Path(__file__).resolve().parents[1]
    path = (root / "scripts" / "08_report.py").resolve()
    spec = importlib.util.spec_from_file_location("qf_report", path)
    assert spec is not None and spec.loader is not None
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


def _write_min_metrics_csv(path: Path) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(
        "timestamp_start,timestamp_end,occupancy,inflow,outflow,avg_speed,stagnation_ratio\n"
        "0,1,1,0,0,0,0\n",
        encoding="utf-8",
    )


def _write_min_config(path: Path, *, output_dir: Path) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(
        "input_video_path: data/raw_videos/dummy.mp4\n"
        f"output_dir: {output_dir.as_posix()}\n"
        "roi_polygon: [[0,0],[1,0],[1,1],[0,1]]\n"
        "entry_line: [[0,0],[1,0]]\n"
        "exit_line: [[0,1],[1,1]]\n"
        "frame_sample_fps: 1\n"
        "window_seconds: 1\n",
        encoding="utf-8",
    )


def test_report_full_eval_not_available_when_missing(tmp_path: Path, monkeypatch) -> None:
    report = _load_report_module()

    out_dir = tmp_path / "out"
    cfg_path = tmp_path / "configs" / "t.yaml"
    _write_min_config(cfg_path, output_dir=out_dir)
    _write_min_metrics_csv(out_dir / "metrics_dummy.csv")

    full_root = tmp_path / "mot17_full_eval"
    monkeypatch.setenv("QUEUEFLOW_MOT17_FULL_EVAL_ROOT", str(full_root))

    monkeypatch.setattr(sys, "argv", ["08_report.py", "--config", str(cfg_path)])
    rc = report.main()
    assert rc == 0

    md = (out_dir / "report_dummy.md").read_text(encoding="utf-8")
    assert "## MOT17 Full Images Evaluation (YOLO+Track)" in md
    assert "not available" in md


def test_report_full_eval_handles_malformed_json(tmp_path: Path, monkeypatch) -> None:
    report = _load_report_module()

    out_dir = tmp_path / "out"
    cfg_path = tmp_path / "configs" / "t.yaml"
    _write_min_config(cfg_path, output_dir=out_dir)
    _write_min_metrics_csv(out_dir / "metrics_dummy.csv")

    full_root = tmp_path / "mot17_full_eval"
    bad = full_root / "MOT17-02-SDP" / "eval_summary_queue.json"
    bad.parent.mkdir(parents=True, exist_ok=True)
    bad.write_text("{ not json", encoding="utf-8")
    monkeypatch.setenv("QUEUEFLOW_MOT17_FULL_EVAL_ROOT", str(full_root))

    monkeypatch.setattr(sys, "argv", ["08_report.py", "--config", str(cfg_path)])
    rc = report.main()
    assert rc == 0

    md = (out_dir / "report_dummy.md").read_text(encoding="utf-8")
    assert "## MOT17 Full Images Evaluation (YOLO+Track)" in md
    assert "error reading" in md
