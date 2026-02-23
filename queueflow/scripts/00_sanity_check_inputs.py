from __future__ import annotations

import argparse
import sys
from pathlib import Path

# Allow running from repo root
sys.path.append(str(Path(__file__).resolve().parents[1] / "src"))

from utils.config import ConfigError, load_config


def _fail(msg: str) -> None:
    print(f"[QueueFlow] SANITY CHECK: FAIL - {msg}")


def _ok(msg: str) -> None:
    print(f"[QueueFlow] SANITY CHECK: OK   - {msg}")


def _check_polygon(polygon: list[tuple[float, float]]) -> str | None:
    if not isinstance(polygon, list):
        return "roi_polygon must be a list"
    if len(polygon) < 3:
        return "roi_polygon must have >= 3 points"
    for i, pt in enumerate(polygon):
        if not (isinstance(pt, tuple) and len(pt) == 2):
            return f"roi_polygon point[{i}] must be (x, y)"
        x, y = pt
        if not isinstance(x, (int, float)) or not isinstance(y, (int, float)):
            return f"roi_polygon point[{i}] must be numeric"
    return None


def _check_line(name: str, line: tuple[tuple[float, float], tuple[float, float]]) -> str | None:
    if not (isinstance(line, tuple) and len(line) == 2):
        return f"{name} must be ((x1,y1),(x2,y2))"
    for i, pt in enumerate(line):
        if not (isinstance(pt, tuple) and len(pt) == 2):
            return f"{name} point[{i}] must be (x, y)"
        x, y = pt
        if not isinstance(x, (int, float)) or not isinstance(y, (int, float)):
            return f"{name} point[{i}] must be numeric"
    (x1, y1), (x2, y2) = line
    if float(x1) == float(x2) and float(y1) == float(y2):
        return f"{name} endpoints must differ"
    return None


def main() -> int:
    parser = argparse.ArgumentParser(description="QueueFlow input sanity check (mobile-clip ready)")
    parser.add_argument("--config", required=True, help="Path to config YAML")
    args = parser.parse_args()

    cfg_path = Path(args.config)
    if not cfg_path.exists():
        _fail(f"config not found: {cfg_path}")
        return 1

    try:
        cfg = load_config(cfg_path)
    except ConfigError as e:
        _fail(f"config invalid: {e}")
        return 1
    except Exception as e:  # noqa: BLE001
        _fail(f"failed to load config: {e}")
        return 1

    ok = True

    if cfg.input_video_path.exists():
        _ok(f"input_video_path exists: {cfg.input_video_path}")
    else:
        ok = False
        _fail(f"input_video_path missing: {cfg.input_video_path}")
        print("[QueueFlow] NEXT - If you have your own clip: place it under data/raw_videos/ and update input_video_path in your config.")
        print("[QueueFlow] NEXT - If you want a public demo clip: python scripts/11_download_demo_clips.py --video_id voa_queue")
        print("[QueueFlow] NEXT - Then use: configs/demo_voa_queue.yaml")

    try:
        cfg.output_dir.mkdir(parents=True, exist_ok=True)
        _ok(f"output_dir ready: {cfg.output_dir}")
    except Exception as e:  # noqa: BLE001
        ok = False
        _fail(f"output_dir not writable/creatable: {cfg.output_dir} ({e})")

    err = _check_polygon(cfg.roi_polygon)
    if err is None:
        _ok(f"roi_polygon shape OK (n_points={len(cfg.roi_polygon)})")
    else:
        ok = False
        _fail(err)

    err = _check_line("entry_line", cfg.entry_line)
    if err is None:
        _ok("entry_line shape OK")
    else:
        ok = False
        _fail(err)

    err = _check_line("exit_line", cfg.exit_line)
    if err is None:
        _ok("exit_line shape OK")
    else:
        ok = False
        _fail(err)

    if ok:
        print("[QueueFlow] SANITY CHECK: PASS")
        print("[QueueFlow] TIP - Handheld clips: run scripts/03_inspect_video_qc.py for duration/jitter QC")
        return 0

    print("[QueueFlow] SANITY CHECK: FAIL")
    return 1


if __name__ == "__main__":
    raise SystemExit(main())
