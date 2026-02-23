from __future__ import annotations

import argparse
import csv
import importlib.util
import json
from pathlib import Path


def _repo_root() -> Path:
    return Path(__file__).resolve().parents[1]


def _load_eval_script() -> object:
    # scripts/ is not a package; load by file path.
    path = (_repo_root() / "scripts" / "17_eval_mot17_labels.py").resolve()
    spec = importlib.util.spec_from_file_location("qf_mot17_eval", path)
    assert spec is not None and spec.loader is not None
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


def _write_csv(path: Path, rows: list[dict[str, object]], fieldnames: list[str]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8", newline="") as f:
        w = csv.DictWriter(f, fieldnames=fieldnames)
        w.writeheader()
        for r in rows:
            w.writerow({k: r.get(k, "") for k in fieldnames})


def _write_json(path: Path, payload: dict) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(payload, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="QueueFlow P12.2: batch MOT17 labels-only evaluation")
    parser.add_argument("--mot_root", default="data/raw_datasets/mot17_noimg/")
    parser.add_argument(
        "--sequences",
        nargs="*",
        default=["MOT17-02-SDP", "MOT17-04-SDP", "MOT17-05-SDP"],
        help="Sequences to evaluate",
    )
    parser.add_argument("--bin_seconds", type=int, default=10)
    parser.add_argument("--min_iou", type=float, default=0.3)
    parser.add_argument("--max_age", type=int, default=30)
    args = parser.parse_args(argv)

    eval_mod = _load_eval_script()

    out_root = (_repo_root() / "data" / "processed" / "mot17_eval").resolve()

    results: list[dict[str, object]] = []
    artefacts: dict[str, str] = {}

    for seq in list(args.sequences):
        rc = eval_mod.main(
            [
                "--mot_root",
                str(args.mot_root),
                "--sequence",
                str(seq),
                "--bin_seconds",
                str(int(args.bin_seconds)),
                "--min_iou",
                str(float(args.min_iou)),
                "--max_age",
                str(int(args.max_age)),
            ]
        )
        if rc != 0:
            raise SystemExit(f"eval failed for {seq} (rc={rc})")

        summary_path = (out_root / seq / f"eval_summary_{seq}.json").resolve()
        payload = json.loads(summary_path.read_text(encoding="utf-8"))
        metrics = payload.get("metrics", {}) if isinstance(payload, dict) else {}

        def _get(d: dict, *keys: str):
            cur = d
            for k in keys:
                if not isinstance(cur, dict) or k not in cur:
                    return None
                cur = cur[k]
            return cur

        results.append(
            {
                "sequence": seq,
                "bin_seconds": payload.get("bin_seconds"),
                "occupancy_mae": _get(metrics, "occupancy", "mae"),
                "occupancy_mape_excluding_gt_zero": _get(metrics, "occupancy", "mape_excluding_gt_zero"),
                "inflow_mae": _get(metrics, "inflow", "mae"),
                "outflow_mae": _get(metrics, "outflow", "mae"),
                "eval_summary_json": str(summary_path.relative_to(_repo_root())),
            }
        )

    summary_csv = (out_root / "mot17_batch_summary.csv").resolve()
    summary_json = (out_root / "mot17_batch_summary.json").resolve()

    fieldnames = [
        "sequence",
        "bin_seconds",
        "occupancy_mae",
        "occupancy_mape_excluding_gt_zero",
        "inflow_mae",
        "outflow_mae",
        "eval_summary_json",
    ]
    _write_csv(summary_csv, results, fieldnames)

    artefacts["batch_summary_csv"] = str(summary_csv.relative_to(_repo_root()))
    artefacts["batch_summary_json"] = str(summary_json.relative_to(_repo_root()))

    _write_json(
        summary_json,
        {
            "mot_root": str(args.mot_root),
            "bin_seconds": int(args.bin_seconds),
            "tracker": {"name": "iou", "min_iou": float(args.min_iou), "max_age": int(args.max_age)},
            "sequences": list(args.sequences),
            "rows": results,
            "artefacts": artefacts,
        },
    )

    print("batch_eval_ok")
    print(f"csv={summary_csv}")
    print(f"json={summary_json}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
