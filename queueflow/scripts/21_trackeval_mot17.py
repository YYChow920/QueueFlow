from __future__ import annotations

import argparse
import json
import sys
from datetime import datetime, timezone
from pathlib import Path

import shutil


def _now_iso() -> str:
    return datetime.now(timezone.utc).isoformat()


def _resolve_seq_dir(mot_root: Path, sequence: str) -> Path:
    mot_root = mot_root.resolve()

    candidates = [mot_root / "extracted", mot_root]
    extract_root = None
    for c in candidates:
        if (c / "train").exists():
            extract_root = c
            break
        if c.exists() and c.is_dir():
            sub = [p for p in c.iterdir() if p.is_dir() and (p / "train").exists()]
            if sub:
                extract_root = sub[0]
                break

    if extract_root is None:
        raise SystemExit(
            f"MOT17 full dataset not found under {mot_root}. Run: python scripts/19_download_mot17_full.py"
        )

    seq_dir = (extract_root / "train" / sequence).resolve()
    if not seq_dir.exists():
        raise SystemExit(f"sequence not found: {seq_dir}")
    return seq_dir


def _repo_root() -> Path:
    return Path(__file__).resolve().parents[1]


def _repo_relative_path(path: Path) -> str:
    try:
        return str(path.resolve().relative_to(_repo_root()))
    except Exception:
        return str(path)


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="QueueFlow P12.3: run TrackEval MOT metrics on MOT17-02-SDP")
    parser.add_argument("--sequence", default="MOT17-02-SDP")
    parser.add_argument("--mot_root", default="data/raw_datasets/mot17_full/")
    parser.add_argument(
        "--pred_path",
        default=None,
        help="Path to MOTChallenge-format predictions (default: data/processed/mot17_full_eval/<SEQ>/preds_ultralytics.txt)",
    )
    args = parser.parse_args(argv)

    seq = str(args.sequence)
    mot_root = Path(args.mot_root).resolve()

    seq_dir = _resolve_seq_dir(mot_root, seq)
    gt_path = (seq_dir / "gt" / "gt.txt").resolve()

    out_dir = (Path("data/processed/mot17_full_eval") / seq).resolve()
    out_dir.mkdir(parents=True, exist_ok=True)
    pred_path = (
        Path(args.pred_path).resolve()
        if args.pred_path is not None
        else (out_dir / "preds_ultralytics.txt").resolve()
    )

    summary_path = (out_dir / "trackeval_summary.json").resolve()

    # Optional dependency: TrackEval
    # We do not vendor it; we provide a compliant install/run path.
    try:
        import trackeval  # type: ignore
    except Exception:
        print("TrackEval is not installed; skipping MOT metrics.")
        print("Install (example, optional):")
        print("  python -m pip install git+https://github.com/JonathonLuiten/TrackEval.git")
        print("Then re-run:")
        print(f"  python scripts/21_trackeval_mot17.py --sequence {seq}")
        return 2

    if not gt_path.exists():
        raise SystemExit(f"gt.txt not found: {gt_path}")
    if not pred_path.exists():
        raise SystemExit(f"preds not found: {pred_path} (run scripts/20_run_ultralytics_on_mot17.py)")

    def _to_builtin(x: object) -> object:
        if x is None or isinstance(x, (str, int, float, bool)):
            return x
        if isinstance(x, dict):
            return {str(k): _to_builtin(v) for k, v in x.items()}
        if isinstance(x, (list, tuple)):
            return [_to_builtin(v) for v in x]
        if hasattr(x, "item"):
            try:
                return x.item()  # type: ignore[attr-defined]
            except Exception:
                pass
        if hasattr(x, "tolist"):
            try:
                return x.tolist()  # type: ignore[attr-defined]
            except Exception:
                pass
        return str(x)

    # TrackEval expects a trackers folder containing <tracker>/<seq>.txt
    work_dir = (out_dir / "trackeval").resolve()
    trackers_folder = (work_dir / "trackers").resolve()
    tracker_name = "ultralytics"
    tracker_dir = (trackers_folder / tracker_name).resolve()
    tracker_dir.mkdir(parents=True, exist_ok=True)
    tracker_seq_path = (tracker_dir / f"{seq}.txt").resolve()
    shutil.copyfile(pred_path, tracker_seq_path)

    # Create a minimal seqmap file.
    seqmap_path = (work_dir / "seqmaps" / f"{seq}.txt").resolve()
    seqmap_path.parent.mkdir(parents=True, exist_ok=True)
    seqmap_path.write_text("name\n" + seq + "\n", encoding="utf-8")

    train_dir = seq_dir.parent.resolve()

    eval_config = trackeval.Evaluator.get_default_eval_config()
    eval_config.update(
        {
            "USE_PARALLEL": False,
            "NUM_PARALLEL_CORES": 1,
            "PRINT_RESULTS": False,
            "PRINT_CONFIG": False,
            "DISPLAY_LESS_PROGRESS": True,
            "TIME_PROGRESS": False,
        }
    )

    dataset_config = trackeval.datasets.MotChallenge2DBox.get_default_dataset_config()
    dataset_config.update(
        {
            "GT_FOLDER": str(train_dir),
            "TRACKERS_FOLDER": str(trackers_folder),
            "OUTPUT_FOLDER": str(work_dir / "output"),
            "TRACKERS_TO_EVAL": [tracker_name],
            "SEQMAP_FILE": str(seqmap_path),
            "BENCHMARK": "MOT17",
            "SPLIT_TO_EVAL": "train",
            "TRACKER_SUB_FOLDER": "",
            "OUTPUT_SUB_FOLDER": "",
        }
    )

    metrics_list = [
        trackeval.metrics.HOTA(),
        trackeval.metrics.CLEAR(),
        trackeval.metrics.Identity(),
    ]

    evaluator = trackeval.Evaluator(eval_config)
    dataset_list = [trackeval.datasets.MotChallenge2DBox(dataset_config)]

    try:
        output_res, output_msg = evaluator.evaluate(dataset_list, metrics_list)
    except Exception as e:
        print("TrackEval evaluation failed.")
        print(f"GT folder: {train_dir}")
        print(f"Tracker file: {tracker_seq_path}")
        print(f"error: {e}")
        return 2

    # Best-effort extraction of headline metrics.
    dataset_name = dataset_list[0].get_name()
    combined = None
    try:
        combined = output_res.get(dataset_name, {}).get(tracker_name, {}).get("COMBINED_SEQ")
    except Exception:
        combined = None

    def _get_metric(comb: dict | None, metric_key: str, field_key: str) -> float | None:
        if not isinstance(comb, dict):
            return None
        # Direct lookup
        m = comb.get(metric_key)
        if isinstance(m, dict) and field_key in m:
            v = m.get(field_key)
            if isinstance(v, (int, float)):
                return float(v)
        # Fuzzy key match
        for k, v in comb.items():
            if str(k).lower() == metric_key.lower() and isinstance(v, dict) and field_key in v:
                vv = v.get(field_key)
                if isinstance(vv, (int, float)):
                    return float(vv)
        return None

    hota = _get_metric(combined, "HOTA", "HOTA")
    mota = _get_metric(combined, "CLEAR", "MOTA")
    idf1 = _get_metric(combined, "Identity", "IDF1")

    payload = {
        "created_at": _now_iso(),
        "sequence": seq,
        "gt_path": _repo_relative_path(gt_path),
        "pred_path": _repo_relative_path(pred_path),
        "trackeval": {
            "HOTA": hota,
            "MOTA": mota,
            "IDF1": idf1,
        },
        "artefacts": {
            "seqmap_file": _repo_relative_path(seqmap_path),
            "tracker_seq_file": _repo_relative_path(tracker_seq_path),
        },
        "raw": {
            "output_res": _to_builtin(output_res),
            "output_msg": _to_builtin(output_msg),
        },
    }
    summary_path.write_text(json.dumps(payload, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")

    print("trackeval_ok")
    print(f"summary={summary_path}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
