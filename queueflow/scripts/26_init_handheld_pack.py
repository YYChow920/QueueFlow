from __future__ import annotations

import argparse
import sys
from pathlib import Path

# Allow running from repo root
sys.path.append(str(Path(__file__).resolve().parents[1] / "src"))

from utils.handheld_pack import (
    init_handheld_pack,
    scan_videos,
)


def main() -> int:
    parser = argparse.ArgumentParser(description="Initialize a private handheld clip pack (configs + manifest)")
    parser.add_argument("--input_dir", default="data/raw_videos/oceanpark_real/", help="Directory containing private clips")
    parser.add_argument("--pack_id", required=True, help="Pack identifier (used in output folder names)")
    parser.add_argument("--mode", choices=["standard", "solutions", "both"], default="both")
    args = parser.parse_args()

    repo_root = Path(__file__).resolve().parents[1]

    input_dir = Path(args.input_dir).expanduser()
    if not input_dir.is_absolute():
        input_dir = (repo_root / input_dir).resolve()

    # A quick scan gives a clearer error message for empty folders.
    try:
        if not scan_videos(input_dir):
            print(
                "[QueueFlow] No video files found in input_dir. Expected one or more of: *.mp4, *.mov, *.webm",
                file=sys.stderr,
            )
            print(f"[QueueFlow] input_dir: {input_dir}", file=sys.stderr)
            return 2
    except Exception as e:  # noqa: BLE001
        print(f"[QueueFlow] ERROR: {e}", file=sys.stderr)
        return 2

    try:
        manifest_path, cfg_dir, _out_root = init_handheld_pack(
            repo_root=repo_root,
            input_dir=input_dir,
            pack_id=args.pack_id,
            mode=args.mode,
        )
    except Exception as e:  # noqa: BLE001
        print(f"[QueueFlow] ERROR: {e}", file=sys.stderr)
        return 2

    print(f"[QueueFlow] Pack initialized: {args.pack_id}")
    print(f"[QueueFlow] Configs: {cfg_dir.relative_to(repo_root).as_posix()}/")
    print(f"[QueueFlow] Manifest (PRIVATE, gitignored): {manifest_path.relative_to(repo_root).as_posix()}")
    print("\n[QueueFlow] Next (per clip):")
    print("  python scripts/00_sanity_check_inputs.py --config <cfg>")
    print("  python scripts/03_inspect_video_qc.py --config <cfg>")
    print("  python scripts/02_export_first_frame.py --config <cfg>")
    print("  python scripts/03_preview_overlay.py --config <cfg> --max-seconds 10")
    print("\n[QueueFlow] Batch run:")
    print(f"  python scripts/23_batch_run_manifest.py --manifest {manifest_path.relative_to(repo_root).as_posix()} --continue-on-error")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
