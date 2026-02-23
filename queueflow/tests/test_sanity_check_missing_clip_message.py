from __future__ import annotations

import subprocess
import sys
from pathlib import Path


def test_sanity_check_missing_clip_prints_demo_hint(tmp_path: Path) -> None:
    cfg_path = tmp_path / "missing_clip.yaml"
    cfg_path.write_text(
        """
input_video_path: data/raw_videos/this_file_should_not_exist.mp4
output_dir: data/processed/_tmp_missing_clip

detector_weights_path: yolov8n.pt

frame_sample_fps: 5
resize_width: 640
window_seconds: 2

roi_polygon:
  - [0, 0]
  - [10, 0]
  - [10, 10]
  - [0, 10]

entry_line:
  - [0, 5]
  - [10, 5]
exit_line:
  - [0, 2]
  - [10, 2]

entry_direction: ANY
exit_direction: ANY

forecast_bin_seconds: 10
forecast_horizon_minutes: 120
forecast_mode: projection
projection_step_seconds: 10
rate_estimation_window_seconds: 60
scenario_busy_lambda_multiplier: 1.2
scenario_relief_mu_multiplier: 1.3

recommend_occupancy_high_threshold: 30
recommend_net_inflow_threshold: 5
recommend_stagnation_threshold: 0.6
recommend_persistence_steps: 2
""".lstrip(),
        encoding="utf-8",
    )

    repo_root = Path(__file__).resolve().parents[1]
    script = repo_root / "scripts" / "00_sanity_check_inputs.py"

    result = subprocess.run(
        [sys.executable, str(script), "--config", str(cfg_path)],
        cwd=str(repo_root),
        capture_output=True,
        text=True,
    )

    # Missing clip should still be a failure.
    assert result.returncode == 1

    combined = (result.stdout + "\n" + result.stderr).lower()
    assert "11_download_demo_clips.py" in combined
    assert "--video_id voa_queue" in combined
    assert "configs/demo_voa_queue.yaml" in combined
