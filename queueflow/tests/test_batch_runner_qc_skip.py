from __future__ import annotations

import csv
import importlib.util
import json
import sys
from pathlib import Path


def _load_batch_module() -> object:
    root = Path(__file__).resolve().parents[1]
    path = (root / "scripts" / "23_batch_run_manifest.py").resolve()
    spec = importlib.util.spec_from_file_location("qf_batch", path)
    assert spec is not None and spec.loader is not None
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


def test_batch_runner_skips_too_short_when_qc_flagged(tmp_path: Path, monkeypatch) -> None:
    batch = _load_batch_module()

    repo_root = tmp_path
    (repo_root / "configs").mkdir(parents=True, exist_ok=True)

    # Minimal config (used only to derive output_dir + video_id)
    cfg_path = repo_root / "configs" / "c.yaml"
    cfg_path.write_text(
        "input_video_path: data/raw_videos/private_clip.mp4\n"
        "output_dir: data/processed/handheld_real/pack/clip1\n"
        "roi_polygon: [[0,0],[1,0],[1,1],[0,1]]\n"
        "entry_line: [[0,0],[1,0]]\n"
        "exit_line: [[0,1],[1,1]]\n"
        "frame_sample_fps: 1\n"
        "window_seconds: 1\n",
        encoding="utf-8",
    )

    # QC JSON: too_short=true
    qc_dir = repo_root / "data" / "processed" / "handheld_real" / "pack" / "clip1" / "qc"
    qc_dir.mkdir(parents=True, exist_ok=True)
    qc_path = qc_dir / "video_qc_private_clip.json"
    qc_path.write_text(json.dumps({"qc_flags": {"too_short": True, "shaky": False}}), encoding="utf-8")

    manifest = repo_root / "m.csv"
    with manifest.open("w", encoding="utf-8", newline="") as f:
        w = csv.writer(f)
        w.writerow(["clip_id", "config_path", "mode"])
        w.writerow(["clip1", "configs/c.yaml", "standard"])

    out_dir = repo_root / "out"

    monkeypatch.setattr(
        sys,
        "argv",
        [
            "23_batch_run_manifest.py",
            "--manifest",
            str(manifest),
            "--repo-root",
            str(repo_root),
            "--out-dir",
            str(out_dir),
        ],
    )

    rc = batch.main()
    assert rc == 0

    summary = out_dir / "batch_summary.csv"
    rows = list(csv.DictReader(summary.open("r", encoding="utf-8", newline="")))
    assert len(rows) == 1
    assert rows[0]["status"] == "SKIPPED_TOO_SHORT"
