from __future__ import annotations

import csv
from pathlib import Path

from utils.batch_run import derive_standard_artifacts, parse_batch_manifest_csv


def test_parse_batch_manifest_defaults_pipeline_and_clip_id(tmp_path: Path) -> None:
    manifest = tmp_path / "m.csv"
    with manifest.open("w", encoding="utf-8", newline="") as f:
        w = csv.writer(f)
        w.writerow(["config_path"])
        w.writerow(["configs/demo_voa_queue.yaml"])

    items = parse_batch_manifest_csv(manifest)
    assert len(items) == 1
    assert items[0].pipeline == "standard"
    assert items[0].clip_id == "demo_voa_queue"


def test_derive_artifacts_builds_expected_names(tmp_path: Path) -> None:
    repo_root = tmp_path
    cfg_path = tmp_path / "configs" / "c.yaml"
    cfg_path.parent.mkdir(parents=True, exist_ok=True)
    (tmp_path / "data" / "raw_videos").mkdir(parents=True, exist_ok=True)

    cfg_path.write_text(
        "input_video_path: data/raw_videos/sample.mp4\n"
        "output_dir: data/processed/out\n"
        "roi_polygon: [[0,0],[1,0],[1,1],[0,1]]\n"
        "entry_line: [[0,0],[1,0]]\n"
        "exit_line: [[0,1],[1,1]]\n"
        "frame_sample_fps: 1\n"
        "window_seconds: 1\n",
        encoding="utf-8",
    )

    artifacts = derive_standard_artifacts(config_path=cfg_path, repo_root=repo_root)
    assert artifacts["video_id"] == "sample"
    assert artifacts["metrics_csv"].name == "metrics_sample.csv"
    assert artifacts["report_md"].name == "report_sample.md"
    assert artifacts["latency_json"].name == "latency_profile_sample.json"
