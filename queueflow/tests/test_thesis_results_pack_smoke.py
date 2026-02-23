from __future__ import annotations

import csv
import json
import subprocess
import sys
from pathlib import Path


def test_thesis_results_pack_builder_smoke(tmp_path: Path) -> None:
    # Arrange minimal artefacts (derived only)
    metrics_csv = tmp_path / "metrics_testvideo.csv"
    with metrics_csv.open("w", encoding="utf-8", newline="") as f:
        w = csv.writer(f)
        w.writerow(["timestamp_start", "timestamp_end", "occupancy", "inflow", "outflow"])
        for i in range(10):
            w.writerow([i * 2, i * 2 + 2, i, i % 3, (i + 1) % 3])

    latency_json = tmp_path / "latency_profile_testvideo.json"
    latency_json.write_text(
        json.dumps(
            {
                "effective_fps": 12.3,
                "breakdown_ms_per_frame": {
                    "decode_resize": 1.1,
                    "detect": 5.5,
                    "track": 2.2,
                    "postprocess": 0.8,
                },
            }
        ),
        encoding="utf-8",
    )

    batch_summary = tmp_path / "batch_summary.csv"
    with batch_summary.open("w", encoding="utf-8", newline="") as f:
        w = csv.writer(f)
        w.writerow(
            [
                "clip_id",
                "pipeline",
                "status",
                "warnings",
                "config_path",
                "elapsed_s",
                "output_dir",
                "report_md",
                "metrics_csv",
                "latency_json",
            ]
        )
        w.writerow(
            [
                "clip_x",
                "standard",
                "OK",
                "",
                "configs/demo_voa_queue.yaml",
                "1.0",
                str(tmp_path / "out"),
                str(tmp_path / "report.md"),
                str(metrics_csv),
                str(latency_json),
            ]
        )

    out_dir = tmp_path / "results_pack"

    # Act
    script_path = Path(__file__).resolve().parents[1] / "scripts" / "28_build_thesis_results_pack.py"
    subprocess.run(
        [
            sys.executable,
            str(script_path),
            "--batch_summary_csv",
            str(batch_summary),
            "--out_dir",
            str(out_dir),
        ],
        check=True,
        capture_output=True,
        text=True,
    )

    # Assert key outputs exist and are non-empty
    assert (out_dir / "results_pack.md").exists()
    assert (out_dir / "figures" / "fig_01_occupancy_timeseries.pdf").stat().st_size > 0
    assert (out_dir / "figures" / "fig_02_inout_timeseries.pdf").stat().st_size > 0
    assert (out_dir / "figures" / "fig_03_latency_breakdown.pdf").stat().st_size > 0

    assert (out_dir / "tables" / "table_clip_summary.csv").stat().st_size > 0
    assert (out_dir / "tables" / "table_clip_summary.md").stat().st_size > 0
    assert (out_dir / "tables" / "table_clip_summary.tex").stat().st_size > 0
