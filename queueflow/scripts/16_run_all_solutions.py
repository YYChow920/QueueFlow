from __future__ import annotations

import argparse
import subprocess
import sys
from pathlib import Path


def _run(cmd: list[str], *, cwd: Path) -> int:
    proc = subprocess.run(cmd, cwd=str(cwd))
    return int(proc.returncode)


def main() -> int:
    parser = argparse.ArgumentParser(description="QueueFlow Phase 11.2: run Solutions metrics through forecast/recommend/report")
    parser.add_argument("--config", required=True, help="Config YAML path")
    parser.add_argument("--max-seconds", type=float, default=None, help="Optional cap for Solutions counting (passed to scripts/15_run_solutions_count.py)")
    args = parser.parse_args()

    repo_root = Path(__file__).resolve().parents[1]
    cfg_path = Path(args.config)
    if not cfg_path.is_absolute():
        cfg_path = (repo_root / cfg_path).resolve()
    if not cfg_path.exists():
        print(f"[QueueFlow] Config not found: {cfg_path}", file=sys.stderr)
        return 2

    # Derive video_id and output_dir from YAML (lightweight read; keeps us independent of src config schema).
    try:
        import yaml  # type: ignore

        raw = yaml.safe_load(cfg_path.read_text(encoding="utf-8"))
        if not isinstance(raw, dict):
            raise ValueError("config must be a YAML mapping")
        input_video_path = Path(str(raw["input_video_path"]))
        output_dir = Path(str(raw["output_dir"]))
    except Exception as e:  # noqa: BLE001
        print(f"[QueueFlow] Failed to read config for paths: {e}", file=sys.stderr)
        return 2

    video_id = input_video_path.stem
    solutions_metrics = (repo_root / output_dir / f"metrics_solutions_{video_id}.csv").resolve()

    # Step A: Solutions counting
    cmd = [sys.executable, str(repo_root / "scripts" / "15_run_solutions_count.py"), "--config", str(cfg_path)]
    if args.max_seconds is not None:
        cmd += ["--max-seconds", str(args.max_seconds)]

    rc = _run(cmd, cwd=repo_root)
    if rc != 0:
        print("[QueueFlow] 16_run_all_solutions failed at step=solutions_count", file=sys.stderr)
        return rc

    if not solutions_metrics.exists():
        print(f"[QueueFlow] Expected Solutions metrics not found: {solutions_metrics}", file=sys.stderr)
        return 2

    # Step B: Existing pipeline stages using metrics override
    steps: list[tuple[str, Path, list[str]]] = [
        (
            "forecast",
            repo_root / "scripts" / "06_run_forecast.py",
            ["--config", str(cfg_path), "--metrics-input-path", str(solutions_metrics)],
        ),
        (
            "recommend",
            repo_root / "scripts" / "07_recommend.py",
            ["--config", str(cfg_path), "--metrics-input-path", str(solutions_metrics)],
        ),
        (
            "report",
            repo_root / "scripts" / "08_report.py",
            [
                "--config",
                str(cfg_path),
                "--metrics-input-path",
                str(solutions_metrics),
                "--metrics-source",
                "solutions",
            ],
        ),
    ]

    for step_name, script_path, extra_args in steps:
        cmd = [sys.executable, str(script_path)] + extra_args
        rc = _run(cmd, cwd=repo_root)
        if rc != 0:
            print(f"[QueueFlow] 16_run_all_solutions failed at step={step_name}", file=sys.stderr)
            return rc

    print("[QueueFlow] 16_run_all_solutions done")
    print(f"[QueueFlow] Solutions metrics used: {solutions_metrics}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
