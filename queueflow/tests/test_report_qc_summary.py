from __future__ import annotations

import json
import subprocess
import sys
from pathlib import Path


def _repo_root() -> Path:
    # tests/ is directly under queueflow/
    return Path(__file__).resolve().parents[1]


def _write_minimal_metrics_csv(path: Path) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(
        "timestamp_start,timestamp_end,occupancy,inflow,outflow,stagnation_ratio\n"
        "0,2,0,0,0,0.0\n",
        encoding="utf-8",
    )


def test_report_includes_qc_summary(tmp_path: Path) -> None:
    repo = _repo_root()
    out_dir = tmp_path / "out"

    video_id = "dummy_clip"

    # Minimal config required by src/utils/config.py
    cfg_path = tmp_path / "cfg.yaml"
    cfg_path.write_text(
        "\n".join(
            [
                f"input_video_path: {tmp_path / 'dummy_clip.mp4'}",
                f"output_dir: {out_dir}",
                "roi_polygon:",
                "  - [0, 0]",
                "  - [10, 0]",
                "  - [10, 10]",
                "  - [0, 10]",
                "entry_line:",
                "  - [0, 5]",
                "  - [10, 5]",
                "exit_line:",
                "  - [0, 1]",
                "  - [10, 1]",
                "frame_sample_fps: 5",
                "window_seconds: 2",
            ]
        )
        + "\n",
        encoding="utf-8",
    )

    _write_minimal_metrics_csv(out_dir / f"metrics_{video_id}.csv")

    qc_dir = out_dir / "qc"
    qc_dir.mkdir(parents=True, exist_ok=True)
    qc_payload = {
        "video_metadata": {
            "fps": 30.0,
            "frame_count": 300,
            "duration_seconds": 10.0,
            "resolution": {"width": 640, "height": 360},
        },
        "qc_flags": {"very_short": False, "too_short": True, "shaky": False},
        "recommended_settings": {
            "recommended_window_seconds": 2.0,
            "recommended_forecast_bin_seconds": 30,
        },
    }
    (qc_dir / f"video_qc_{video_id}.json").write_text(
        json.dumps(qc_payload, ensure_ascii=False), encoding="utf-8"
    )

    # Run report script as a subprocess (keeps it close to real usage).
    cmd = [sys.executable, "scripts/08_report.py", "--config", str(cfg_path)]
    subprocess.run(cmd, cwd=str(repo), check=True)

    report_path = out_dir / f"report_{video_id}.md"
    report = report_path.read_text(encoding="utf-8")

    assert "QC:" in report
    assert "duration=10.00s" in report
    assert "fps=30.00" in report
    assert "res=640x360" in report
    assert "too_short=true" in report
    assert "recommended" not in report  # keep it compact; one-liner only


def test_report_handles_missing_qc(tmp_path: Path) -> None:
    repo = _repo_root()
    out_dir = tmp_path / "out"

    video_id = "no_qc_clip"

    cfg_path = tmp_path / "cfg.yaml"
    cfg_path.write_text(
        "\n".join(
            [
                f"input_video_path: {tmp_path / 'no_qc_clip.mp4'}",
                f"output_dir: {out_dir}",
                "roi_polygon:",
                "  - [0, 0]",
                "  - [10, 0]",
                "  - [10, 10]",
                "  - [0, 10]",
                "entry_line:",
                "  - [0, 5]",
                "  - [10, 5]",
                "exit_line:",
                "  - [0, 1]",
                "  - [10, 1]",
                "frame_sample_fps: 5",
                "window_seconds: 2",
            ]
        )
        + "\n",
        encoding="utf-8",
    )

    _write_minimal_metrics_csv(out_dir / f"metrics_{video_id}.csv")

    cmd = [sys.executable, "scripts/08_report.py", "--config", str(cfg_path)]
    subprocess.run(cmd, cwd=str(repo), check=True)

    report = (out_dir / f"report_{video_id}.md").read_text(encoding="utf-8")
    assert "QC: not available" in report
    assert "03_inspect_video_qc.py" in report


def test_report_handles_malformed_qc_json(tmp_path: Path) -> None:
    repo = _repo_root()
    out_dir = tmp_path / "out"

    video_id = "malformed_qc_clip"

    cfg_path = tmp_path / "cfg.yaml"
    cfg_path.write_text(
        "\n".join(
            [
                f"input_video_path: {tmp_path / 'malformed_qc_clip.mp4'}",
                f"output_dir: {out_dir}",
                "roi_polygon:",
                "  - [0, 0]",
                "  - [10, 0]",
                "  - [10, 10]",
                "  - [0, 10]",
                "entry_line:",
                "  - [0, 5]",
                "  - [10, 5]",
                "exit_line:",
                "  - [0, 1]",
                "  - [10, 1]",
                "frame_sample_fps: 5",
                "window_seconds: 2",
            ]
        )
        + "\n",
        encoding="utf-8",
    )

    _write_minimal_metrics_csv(out_dir / f"metrics_{video_id}.csv")

    qc_dir = out_dir / "qc"
    qc_dir.mkdir(parents=True, exist_ok=True)
    (qc_dir / f"video_qc_{video_id}.json").write_text("{not: valid json", encoding="utf-8")

    cmd = [sys.executable, "scripts/08_report.py", "--config", str(cfg_path)]
    subprocess.run(cmd, cwd=str(repo), check=True)

    report = (out_dir / f"report_{video_id}.md").read_text(encoding="utf-8")
    assert "QC: error reading qc json" in report
