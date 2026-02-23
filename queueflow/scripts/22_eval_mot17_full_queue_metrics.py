from __future__ import annotations

import argparse
import csv
import json
import sys
from datetime import datetime, timezone
from pathlib import Path

# Allow running from repo root
sys.path.append(str(Path(__file__).resolve().parents[1] / "src"))

from mot.mot17 import group_rows_by_frame, read_gt, read_mot_txt, read_seqinfo
from mot.mot_queue_metrics import TrackBox, compute_queueflow_like_metrics
from timeseries.binning import bin_metrics_rows


def _repo_root() -> Path:
    return Path(__file__).resolve().parents[1]


def _repo_relative_path(path: Path) -> str:
    try:
        return str(path.resolve().relative_to(_repo_root()))
    except Exception:
        return str(path)


def _now_iso() -> str:
    return datetime.now(timezone.utc).isoformat()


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


def _mae(y_true: list[float], y_pred: list[float]) -> float:
    if len(y_true) != len(y_pred):
        raise ValueError("length mismatch")
    if not y_true:
        return 0.0
    return float(sum(abs(a - b) for a, b in zip(y_true, y_pred)) / len(y_true))


def _mape_excluding_gt_zero(y_true: list[float], y_pred: list[float]) -> float | None:
    if len(y_true) != len(y_pred):
        raise ValueError("length mismatch")
    terms: list[float] = []
    for a, b in zip(y_true, y_pred):
        if a == 0.0:
            continue
        terms.append(abs(a - b) / abs(a))
    if not terms:
        return None
    return float(sum(terms) / len(terms))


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


def _as_trackboxes_from_rows(frame: int, rows: list[dict[str, object]]) -> list[TrackBox]:
    out: list[TrackBox] = []
    for r in rows:
        out.append(
            TrackBox(
                frame=frame,
                track_id=int(r["id"]),
                x=float(r["x"]),
                y=float(r["y"]),
                w=float(r["w"]),
                h=float(r["h"]),
            )
        )
    return out


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="QueueFlow P12.3: evaluate QueueFlow-style metrics on MOT17 full images")
    parser.add_argument("--sequence", default="MOT17-02-SDP")
    parser.add_argument("--mot_root", default="data/raw_datasets/mot17_full/")
    parser.add_argument(
        "--pred_path",
        default=None,
        help="MOTChallenge-format predictions (default: data/processed/mot17_full_eval/<SEQ>/preds_ultralytics.txt)",
    )
    parser.add_argument("--output_dir", default=None)
    parser.add_argument("--bin_seconds", type=int, default=10)
    parser.add_argument("--max_frames", type=int, default=None)
    args = parser.parse_args(argv)

    seq = str(args.sequence)
    mot_root = Path(args.mot_root).resolve()

    seq_dir = _resolve_seq_dir(mot_root, seq)
    seqinfo = read_seqinfo(seq_dir)
    W = int(seqinfo["imWidth"])
    H = int(seqinfo["imHeight"])
    fps = float(seqinfo["frameRate"])
    seq_length = int(seqinfo["seqLength"])

    out_dir = (
        Path(args.output_dir).resolve()
        if args.output_dir is not None
        else (Path("data/processed/mot17_full_eval") / seq).resolve()
    )
    out_dir.mkdir(parents=True, exist_ok=True)

    pred_path = (
        Path(args.pred_path).resolve()
        if args.pred_path is not None
        else (out_dir / "preds_ultralytics.txt").resolve()
    )

    if not pred_path.exists():
        raise SystemExit(f"preds not found: {pred_path} (run scripts/20_run_ultralytics_on_mot17.py)")

    gt_df = read_gt(seq_dir)
    pred_df = read_mot_txt(pred_path)

    gt_by_frame = group_rows_by_frame(gt_df)
    pred_by_frame = group_rows_by_frame(pred_df)

    # Align evaluation length with available predictions.
    pred_frames = [int(r.get("frame", 0)) for r in pred_df.rows]
    max_pred_frame = max(pred_frames) if pred_frames else 0
    eval_seq_length = min(seq_length, max_pred_frame) if max_pred_frame > 0 else seq_length
    if args.max_frames is not None:
        eval_seq_length = min(eval_seq_length, int(args.max_frames))

    gt_boxes_by_frame: dict[int, list[TrackBox]] = {}
    pred_boxes_by_frame: dict[int, list[TrackBox]] = {}

    for f in range(1, int(eval_seq_length) + 1):
        gt_boxes_by_frame[f] = _as_trackboxes_from_rows(f, gt_by_frame.get(f, []))
        pred_boxes_by_frame[f] = _as_trackboxes_from_rows(f, pred_by_frame.get(f, []))

    metrics_gt = compute_queueflow_like_metrics(
        boxes_by_frame=gt_boxes_by_frame,
        fps=fps,
        seq_length=int(eval_seq_length),
        frame_width=W,
        frame_height=H,
        direction="NEG_TO_POS",
    )
    metrics_pred = compute_queueflow_like_metrics(
        boxes_by_frame=pred_boxes_by_frame,
        fps=fps,
        seq_length=int(eval_seq_length),
        frame_width=W,
        frame_height=H,
        direction="NEG_TO_POS",
    )

    fields = [
        "timestamp_start",
        "timestamp_end",
        "occupancy",
        "inflow",
        "outflow",
        "avg_speed",
        "stagnation_ratio",
    ]

    gt_csv = (out_dir / "metrics_gt.csv").resolve()
    pred_csv = (out_dir / "metrics_pred.csv").resolve()
    _write_csv(gt_csv, metrics_gt, fields)
    _write_csv(pred_csv, metrics_pred, fields)

    binned_gt = bin_metrics_rows(metrics_gt, bin_seconds=int(args.bin_seconds))
    binned_pred = bin_metrics_rows(metrics_pred, bin_seconds=int(args.bin_seconds))

    bgt_csv = (out_dir / "binned_metrics_gt.csv").resolve()
    bpred_csv = (out_dir / "binned_metrics_pred.csv").resolve()
    _write_csv(bgt_csv, binned_gt, fields)
    _write_csv(bpred_csv, binned_pred, fields)

    occ_gt = [float(r["occupancy"]) for r in metrics_gt]
    occ_pred = [float(r["occupancy"]) for r in metrics_pred]
    in_gt = [float(r["inflow"]) for r in metrics_gt]
    in_pred = [float(r["inflow"]) for r in metrics_pred]
    out_gt = [float(r["outflow"]) for r in metrics_gt]
    out_pred = [float(r["outflow"]) for r in metrics_pred]

    summary = {
        "created_at": _now_iso(),
        "sequence": seq,
        "mot_root": _repo_relative_path(mot_root),
        "pred_path": _repo_relative_path(pred_path),
        "bin_seconds": int(args.bin_seconds),
        "fps": fps,
        "seq_length": int(eval_seq_length),
        "geometry_defaults": {
            "roi": "full_frame",
            "line": {"type": "vertical_midline", "x": W / 2.0},
            "direction": "NEG_TO_POS (left->right)",
        },
        "metrics": {
            "occupancy": {
                "mae": _mae(occ_gt, occ_pred),
                "mape_excluding_gt_zero": _mape_excluding_gt_zero(occ_gt, occ_pred),
            },
            "inflow": {"mae": _mae(in_gt, in_pred)},
            "outflow": {"mae": _mae(out_gt, out_pred)},
        },
        "notes": [
            "This is a full-images evaluation: predictions are produced by running Ultralytics YOLO+tracker on MOT17 img1 frames.",
            "GT rows with conf=0 are ignored (MOTChallenge ignore flag). Predictions treat all rows as active.",
            "Defaults use full-frame ROI and vertical midline; adjust geometry if you want scene-specific semantics.",
            "If --max-frames was used for tracking, evaluation is limited to the max predicted frame.",
        ],
        "artefacts": {
            "metrics_gt_csv": _repo_relative_path(gt_csv),
            "metrics_pred_csv": _repo_relative_path(pred_csv),
            "binned_metrics_gt_csv": _repo_relative_path(bgt_csv),
            "binned_metrics_pred_csv": _repo_relative_path(bpred_csv),
        },
    }

    summary_path = (out_dir / "eval_summary_queue.json").resolve()
    _write_json(summary_path, summary)

    if (
        gt_csv.stat().st_size <= 0
        or pred_csv.stat().st_size <= 0
        or bgt_csv.stat().st_size <= 0
        or bpred_csv.stat().st_size <= 0
        or summary_path.stat().st_size <= 0
    ):
        raise SystemExit("expected non-empty outputs, but one or more artefacts are empty")

    print("eval_ok")
    print(f"output_dir={out_dir}")
    print(f"summary={summary_path}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
