from __future__ import annotations

import argparse
import sys
from pathlib import Path

# Allow running from repo root
sys.path.append(str(Path(__file__).resolve().parents[1] / "src"))

from utils.config import load_config  # noqa: E402


def main() -> int:
    parser = argparse.ArgumentParser(
        description=(
            "Print annotation paths and labeling tips (no GUI, no auto-counts, no CSV edits)."
        )
    )
    parser.add_argument("--config", required=True)
    args = parser.parse_args()

    cfg = load_config(args.config)

    video_id = cfg.input_video_path.stem
    base_dir = cfg.output_dir / "annotations" / video_id
    frames_dir = base_dir / "frames"
    labels_real_csv = base_dir / "manual_labels_real.csv"

    print("[QueueFlow] Manual labeling paths")
    print(f"- config: {Path(args.config)}")
    print(f"- video_id: {video_id}")
    print(f"- frames_dir: {frames_dir}")
    print(f"- labels_csv: {labels_real_csv}")
    print()
    print("[QueueFlow] Tips")
    print("- Fill roi_occupancy_manual with integer counts only (no placeholders).")
    print("- Partial gate: label >= 50–100 rows; full gate: 200 rows.")
    print("- If unsure on a frame, leave blank and add a short note.")
    print("- Guide: docs/manual_labelling_guide.md")

    if not frames_dir.exists():
        print()
        print(f"[QueueFlow] WARNING: frames_dir does not exist yet: {frames_dir}")
        print("- Run: python scripts/04_sample_annotation_frames.py --config <cfg> --max-frames 200")

    if not labels_real_csv.exists():
        print()
        print(f"[QueueFlow] WARNING: labels_csv does not exist yet: {labels_real_csv}")
        print("- Create it by copying manual_labels.csv to manual_labels_real.csv")

    return 0


if __name__ == "__main__":
    raise SystemExit(main())
