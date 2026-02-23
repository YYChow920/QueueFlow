from __future__ import annotations

import argparse
import subprocess
import sys
from pathlib import Path


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--config",
        action="append",
        help="Config YAML path (repeatable). If omitted, runs all configs/*.yaml.",
    )
    args = parser.parse_args()

    repo_root = Path(__file__).resolve().parents[1]

    if args.config:
        configs = [Path(c) for c in args.config]
    else:
        configs = sorted((repo_root / "configs").glob("*.yaml"))
        if not configs:
            print("[QueueFlow] No configs found under configs/*.yaml", file=sys.stderr)
            return 2

    steps = [
        ("vision", repo_root / "scripts" / "02_run_vision_pipeline.py"),
        ("forecast", repo_root / "scripts" / "06_run_forecast.py"),
        ("recommend", repo_root / "scripts" / "07_recommend.py"),
        ("vision_eval", repo_root / "scripts" / "05_vision_eval.py"),
        ("report", repo_root / "scripts" / "08_report.py"),
    ]

    for cfg in configs:
        cfg_path = cfg if cfg.is_absolute() else (repo_root / cfg)
        if not cfg_path.exists():
            print(f"[QueueFlow] Config not found: {cfg_path}", file=sys.stderr)
            return 2

        print(f"[QueueFlow] Running pipeline for config: {cfg_path}")

        for step_name, script_path in steps:
            cmd = [sys.executable, str(script_path), "--config", str(cfg_path)]
            proc = subprocess.run(cmd, cwd=str(repo_root))

            if proc.returncode == 0:
                continue

            # Optional step: vision_eval can be skipped when no labels filled yet
            if step_name == "vision_eval" and proc.returncode == 2:
                print("[QueueFlow] Skipping vision_eval (no labeled rows yet)")
                continue

            print(f"[QueueFlow] run_all failed at step={step_name}", file=sys.stderr)
            return proc.returncode

    return 0


if __name__ == "__main__":
    raise SystemExit(main())
