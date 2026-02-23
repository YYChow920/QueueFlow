from __future__ import annotations

import argparse
import csv
import json
from pathlib import Path


def _read_last_row_csv(path: Path) -> dict[str, str] | None:
    if not path.exists():
        return None
    with path.open("r", encoding="utf-8", newline="") as f:
        rows = list(csv.DictReader(f))
    if not rows:
        return None
    return rows[-1]


def _maybe_read_text(path: Path) -> str | None:
    if not path.exists():
        return None
    return path.read_text(encoding="utf-8")


def main() -> int:
    parser = argparse.ArgumentParser(description="Summarize an Ultralytics training run into a small JSON")
    parser.add_argument(
        "--run-dir",
        type=Path,
        required=True,
        help="Ultralytics run directory, e.g. runs/detect/train or runs/detect/train2",
    )
    parser.add_argument(
        "--out-json",
        type=Path,
        required=True,
        help="Output JSON path (recommended under output_dir/eval/)",
    )
    args = parser.parse_args()

    run_dir = args.run_dir.expanduser().resolve()
    out_json = args.out_json.expanduser().resolve()

    results_csv = run_dir / "results.csv"
    args_yaml = run_dir / "args.yaml"

    last = _read_last_row_csv(results_csv)

    payload: dict = {
        "run_dir": str(run_dir),
        "files": {
            "results_csv": str(results_csv) if results_csv.exists() else None,
            "args_yaml": str(args_yaml) if args_yaml.exists() else None,
        },
        "args_yaml_text": _maybe_read_text(args_yaml),
        "final_metrics": last,
    }

    out_json.parent.mkdir(parents=True, exist_ok=True)
    out_json.write_text(json.dumps(payload, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")

    print("[QueueFlow] Ultralytics run summary written")
    print(f"- run_dir: {run_dir}")
    print(f"- out_json: {out_json}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
