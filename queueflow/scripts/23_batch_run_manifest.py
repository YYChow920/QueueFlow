from __future__ import annotations

import argparse
import csv
import json
import os
import subprocess
import sys
import time
from datetime import datetime
from pathlib import Path

# Allow running from repo root
sys.path.append(str(Path(__file__).resolve().parents[1] / "src"))

from utils.batch_run import derive_standard_artifacts, parse_batch_manifest_csv


def _repo_relative_path(repo_root: Path, path: Path) -> str:
    try:
        return path.resolve().relative_to(repo_root).as_posix()
    except Exception:
        return str(path)


def _run_to_log(cmd: list[str], *, cwd: Path, log_path: Path, env: dict[str, str] | None = None) -> int:
    log_path.parent.mkdir(parents=True, exist_ok=True)
    with log_path.open("w", encoding="utf-8") as f:
        f.write("$ " + " ".join(cmd) + "\n\n")
        proc = subprocess.run(cmd, cwd=str(cwd), stdout=f, stderr=subprocess.STDOUT, env=env)
        return int(proc.returncode)


def _find_latest_qc_json(qc_dir: Path, video_id: str) -> Path | None:
    candidates = list(qc_dir.glob(f"video_qc_{video_id}*.json"))
    if not candidates:
        return None
    candidates.sort(key=lambda p: p.stat().st_mtime, reverse=True)
    return candidates[0]


def _read_json_object(path: Path) -> dict | None:
    if not path.exists():
        return None
    payload = json.loads(path.read_text(encoding="utf-8"))
    if not isinstance(payload, dict):
        return None
    return payload


def _qc_flags(payload: dict | None) -> tuple[bool | None, bool | None]:
    if not payload:
        return (None, None)
    flags = payload.get("qc_flags")
    if not isinstance(flags, dict):
        return (None, None)
    too_short = flags.get("too_short")
    shaky = flags.get("shaky")
    return (
        bool(too_short) if isinstance(too_short, bool) else None,
        bool(shaky) if isinstance(shaky, bool) else None,
    )


def _pipelines_to_run(pipeline: str) -> list[str]:
    p = (pipeline or "standard").strip().lower()
    if p == "both":
        return ["standard", "solutions"]
    return [p]


def main() -> int:
    parser = argparse.ArgumentParser(description="Batch-run QueueFlow pipelines from a CSV manifest")
    parser.add_argument("--manifest", required=True, help="CSV with columns: clip_id, config_path, pipeline, max_seconds")
    parser.add_argument(
        "--mode",
        choices=["standard", "solutions", "both"],
        default=None,
        help="Optional override for all rows (otherwise uses per-row pipeline/mode)",
    )
    parser.add_argument(
        "--repo-root",
        default=None,
        help="Override repo root (testing / sandbox). Default: inferred from this script location.",
    )
    parser.add_argument(
        "--out-dir",
        default=None,
        help="Batch output directory. Default: data/processed/batch_runs/batch_<timestamp>",
    )
    parser.add_argument("--continue-on-error", action="store_true", help="Continue even if a clip fails")
    parser.add_argument("--dry-run", action="store_true", help="Validate and write summary without running")
    parser.add_argument("--max-clips", type=int, default=None)
    args = parser.parse_args()

    repo_root = (
        Path(args.repo_root).expanduser().resolve()
        if args.repo_root
        else Path(__file__).resolve().parents[1]
    )
    manifest_path = Path(args.manifest).expanduser()
    if not manifest_path.is_absolute():
        manifest_path = (repo_root / manifest_path).resolve()
    if not manifest_path.exists():
        print(f"[QueueFlow] Manifest not found: {manifest_path}", file=sys.stderr)
        return 2

    batch_id = datetime.now().strftime("%Y%m%d_%H%M%S")
    batch_dir = (
        Path(args.out_dir).expanduser().resolve()
        if args.out_dir
        else (repo_root / "data" / "processed" / "batch_runs" / f"batch_{batch_id}").resolve()
    )
    batch_dir.mkdir(parents=True, exist_ok=True)

    try:
        items = parse_batch_manifest_csv(manifest_path)
    except Exception as e:  # noqa: BLE001
        print(f"[QueueFlow] Failed to parse manifest: {e}", file=sys.stderr)
        return 2

    if args.max_clips is not None:
        items = items[: max(0, int(args.max_clips))]

    summary_path = (batch_dir / "batch_summary.csv").resolve()
    logs_dir = (batch_dir / "logs").resolve()

    fieldnames = [
        "clip_id",
        "pipeline",
        "status",
        "warnings",
        "config_path",
        "returncode",
        "elapsed_s",
        "output_dir",
        "input_video_path",
        "report_md",
        "metrics_csv",
        "preview_mp4",
        "latency_json",
        "qc_json",
        "log_path",
        "error",
    ]

    with summary_path.open("w", encoding="utf-8", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=fieldnames)
        writer.writeheader()

        for idx, item in enumerate(items, start=1):
            cfg_path = item.config_path
            if not cfg_path.is_absolute():
                cfg_path = (repo_root / cfg_path).resolve()

            pipelines = _pipelines_to_run(args.mode or item.pipeline)
            print(f"[QueueFlow] ({idx}/{len(items)}) clip_id={item.clip_id} pipeline={'+'.join(pipelines)}")

            for pipeline in pipelines:
                row: dict[str, str] = {
                    "clip_id": item.clip_id,
                    "pipeline": pipeline,
                    "status": "",
                    "warnings": "",
                    "config_path": _repo_relative_path(repo_root, cfg_path),
                    "returncode": "",
                    "elapsed_s": "",
                    "output_dir": "",
                    "input_video_path": "",
                    "report_md": "",
                    "metrics_csv": "",
                    "preview_mp4": "",
                    "latency_json": "",
                    "qc_json": "",
                    "log_path": "",
                    "error": "",
                }

                try:
                    if not cfg_path.exists():
                        raise FileNotFoundError(f"Config not found: {cfg_path}")

                    artifacts = derive_standard_artifacts(config_path=cfg_path, repo_root=repo_root)
                    output_dir = Path(artifacts["output_dir"])
                    video_id = str(artifacts["video_id"])

                    row["output_dir"] = _repo_relative_path(repo_root, output_dir)
                    row["input_video_path"] = _repo_relative_path(repo_root, Path(artifacts["input_video_path"]))
                    row["report_md"] = _repo_relative_path(repo_root, Path(artifacts["report_md"]))
                    row["metrics_csv"] = _repo_relative_path(repo_root, Path(artifacts["metrics_csv"]))
                    row["preview_mp4"] = _repo_relative_path(repo_root, Path(artifacts["preview_mp4"]))
                    row["latency_json"] = _repo_relative_path(repo_root, Path(artifacts["latency_json"]))

                    qc_dir = (output_dir / "qc").resolve()
                    qc_path = _find_latest_qc_json(qc_dir, video_id) if qc_dir.exists() else None
                    qc_payload = _read_json_object(qc_path) if qc_path is not None else None
                    too_short, shaky = _qc_flags(qc_payload)
                    if qc_path is not None:
                        row["qc_json"] = _repo_relative_path(repo_root, qc_path)

                    warnings: list[str] = []
                    if shaky is True:
                        warnings.append("QC_SHAKY")
                    row["warnings"] = ";".join(warnings)

                    if too_short is True:
                        row["status"] = "SKIPPED_TOO_SHORT"
                        writer.writerow(row)
                        continue

                    if args.dry_run:
                        row["status"] = "DRY_RUN"
                        row["returncode"] = "0"
                        row["elapsed_s"] = "0.0"
                        writer.writerow(row)
                        continue

                    log_path = (logs_dir / f"{item.clip_id}_{pipeline}.log").resolve()
                    row["log_path"] = _repo_relative_path(repo_root, log_path)

                    env = os.environ.copy()
                    start = time.perf_counter()

                    if pipeline == "solutions":
                        cmd = [
                            sys.executable,
                            str(repo_root / "scripts" / "16_run_all_solutions.py"),
                            "--config",
                            str(cfg_path),
                        ]
                        if item.max_seconds is not None:
                            cmd += ["--max-seconds", str(item.max_seconds)]
                    else:
                        cmd = [sys.executable, str(repo_root / "scripts" / "run_all.py"), "--config", str(cfg_path)]

                    rc = _run_to_log(cmd, cwd=repo_root, log_path=log_path, env=env)
                    elapsed = time.perf_counter() - start

                    row["status"] = "OK" if rc == 0 else "FAILED"
                    row["returncode"] = str(rc)
                    row["elapsed_s"] = f"{elapsed:.3f}"
                    writer.writerow(row)

                    if rc != 0 and not args.continue_on_error:
                        print(
                            f"[QueueFlow] Batch stopped due to failure clip_id={item.clip_id} rc={rc}",
                            file=sys.stderr,
                        )
                        return rc

                except Exception as e:  # noqa: BLE001
                    row["status"] = "ERROR"
                    row["returncode"] = "2"
                    row["error"] = str(e)
                    writer.writerow(row)
                    if not args.continue_on_error:
                        print(f"[QueueFlow] Batch stopped due to error: {e}", file=sys.stderr)
                        return 2

    print(f"[QueueFlow] Batch summary written to: {summary_path}")
    print(f"[QueueFlow] Next: python scripts/24_build_demo_index.py --summary-csv {summary_path}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
