from __future__ import annotations

import argparse
import csv
import json
import math
import sys
from datetime import datetime, timezone
from pathlib import Path

# Allow running from repo root
sys.path.append(str(Path(__file__).resolve().parents[1] / "src"))

from mot.mot17 import group_rows_by_frame, iter_frames, read_det, read_gt, read_seqinfo
from mot.mot_queue_metrics import TrackBox, compute_queueflow_like_metrics
from mot.simple_iou_tracker import Detection, SimpleIoUTracker
from timeseries.binning import bin_metrics_rows


def _repo_root() -> Path:
    return Path(__file__).resolve().parents[1]


def _repo_relative_path(path: Path) -> str:
    try:
        return str(path.resolve().relative_to(_repo_root()))
    except Exception:
        return str(path)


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


def _now_iso() -> str:
    return datetime.now(timezone.utc).isoformat()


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


def _track_detections(
    *,
    det_by_frame: dict[int, list[dict[str, object]]],
    seq_length: int,
    min_iou: float,
    max_age: int,
) -> dict[int, list[TrackBox]]:
    trk = SimpleIoUTracker(min_iou=min_iou, max_age=max_age)

    out: dict[int, list[TrackBox]] = {}
    for f in iter_frames(seq_length=seq_length):
        rows = det_by_frame.get(f, [])
        dets: list[Detection] = []
        for r in rows:
            conf = float(r.get("conf", 0.0))
            if not math.isfinite(conf):
                continue
            dets.append(
                Detection(
                    frame=f,
                    x=float(r["x"]),
                    y=float(r["y"]),
                    w=float(r["w"]),
                    h=float(r["h"]),
                    conf=max(0.0, conf),
                )
            )

        tracked = trk.update(frame=f, detections=dets)
        out[f] = [
            TrackBox(
                frame=f,
                track_id=int(tb.track_id),
                x=float(tb.x),
                y=float(tb.y),
                w=float(tb.w),
                h=float(tb.h),
            )
            for tb in tracked
        ]
    return out


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="QueueFlow P12.1: MOT17 labels-only evaluation")
    parser.add_argument("--mot_root", default="data/raw_datasets/mot17_noimg/")
    parser.add_argument("--sequence", default="MOT17-02-SDP")
    parser.add_argument("--output_dir", default=None)
    parser.add_argument("--bin_seconds", type=int, default=10)
    parser.add_argument("--tracker", default="iou", choices=["iou"])
    parser.add_argument("--min_iou", type=float, default=0.3)
    parser.add_argument("--max_age", type=int, default=30)
    args = parser.parse_args(argv)

    mot_root = Path(args.mot_root).resolve()
    seq = str(args.sequence)

    # Dataset root may be either mot_root/extracted/<root-with-train> or mot_root/<root-with-train>
    candidates = [mot_root / "extracted", mot_root]
    extract_root = None
    for c in candidates:
        if (c / "train").exists():
            extract_root = c
            break
        # If extracted contains one folder containing train/
        if c.exists() and c.is_dir():
            sub = [p for p in c.iterdir() if p.is_dir() and (p / "train").exists()]
            if sub:
                extract_root = sub[0]
                break

    if extract_root is None:
        raise SystemExit(
            f"MOT17 labels-only dataset not found under {mot_root}. Run: python scripts/13_download_mot17_labels.py"
        )

    seq_dir = (extract_root / "train" / seq).resolve()
    if not seq_dir.exists():
        raise SystemExit(f"sequence not found: {seq_dir}")

    info = read_seqinfo(seq_dir)
    W = int(info["imWidth"])
    H = int(info["imHeight"])
    fps = float(info["frameRate"])
    seq_length = int(info["seqLength"])

    output_dir = (
        Path(args.output_dir).resolve()
        if args.output_dir is not None
        else (Path("data/processed/mot17_eval") / seq).resolve()
    )
    output_dir.mkdir(parents=True, exist_ok=True)

    gt = read_gt(seq_dir)
    det = read_det(seq_dir)

    gt_by_frame = group_rows_by_frame(gt)
    det_by_frame = group_rows_by_frame(det)

    gt_boxes_by_frame: dict[int, list[TrackBox]] = {}
    for f in iter_frames(seq_length=seq_length):
        gt_boxes_by_frame[f] = _as_trackboxes_from_rows(f, gt_by_frame.get(f, []))

    if args.tracker != "iou":
        raise SystemExit(f"unsupported tracker: {args.tracker}")

    pred_boxes_by_frame = _track_detections(
        det_by_frame=det_by_frame,
        seq_length=seq_length,
        min_iou=float(args.min_iou),
        max_age=int(args.max_age),
    )

    metrics_gt = compute_queueflow_like_metrics(
        boxes_by_frame=gt_boxes_by_frame,
        fps=fps,
        seq_length=seq_length,
        frame_width=W,
        frame_height=H,
        direction="NEG_TO_POS",
    )
    metrics_pred = compute_queueflow_like_metrics(
        boxes_by_frame=pred_boxes_by_frame,
        fps=fps,
        seq_length=seq_length,
        frame_width=W,
        frame_height=H,
        direction="NEG_TO_POS",
    )

    # Write per-frame metrics
    gt_csv = (output_dir / f"metrics_gt_{seq}.csv").resolve()
    pred_csv = (output_dir / f"metrics_pred_{seq}.csv").resolve()

    fields = [
        "timestamp_start",
        "timestamp_end",
        "occupancy",
        "inflow",
        "outflow",
        "avg_speed",
        "stagnation_ratio",
    ]
    _write_csv(gt_csv, metrics_gt, fields)
    _write_csv(pred_csv, metrics_pred, fields)

    # Binning
    binned_gt = bin_metrics_rows(metrics_gt, bin_seconds=int(args.bin_seconds))
    binned_pred = bin_metrics_rows(metrics_pred, bin_seconds=int(args.bin_seconds))

    bgt_csv = (output_dir / f"binned_metrics_gt_{seq}.csv").resolve()
    bpred_csv = (output_dir / f"binned_metrics_pred_{seq}.csv").resolve()
    _write_csv(bgt_csv, binned_gt, fields)
    _write_csv(bpred_csv, binned_pred, fields)

    # Summary metrics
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
        "bin_seconds": int(args.bin_seconds),
        "fps": fps,
        "seq_length": seq_length,
        "geometry_defaults": {
            "roi": "full_frame",
            "line": {"type": "vertical_midline", "x": W / 2.0},
            "direction": "NEG_TO_POS (left->right)",
        },
        "tracker": {
            "name": args.tracker,
            "min_iou": float(args.min_iou),
            "max_age": int(args.max_age),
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
            "This is a labels-only evaluation using MOT17 gt.txt and det.txt (no images).",
            "Predicted metrics are computed from det.txt after assigning IDs via a simple greedy IoU tracker.",
            "Defaults use full-frame ROI and vertical midline; adjust geometry if you want scene-specific semantics.",
        ],
        "artefacts": {
            "metrics_gt_csv": _repo_relative_path(gt_csv),
            "metrics_pred_csv": _repo_relative_path(pred_csv),
            "binned_metrics_gt_csv": _repo_relative_path(bgt_csv),
            "binned_metrics_pred_csv": _repo_relative_path(bpred_csv),
        },
    }

    summary_path = (output_dir / f"eval_summary_{seq}.json").resolve()
    _write_json(summary_path, summary)

    # Basic non-empty checks (acceptance-friendly)
    if gt_csv.stat().st_size <= 0 or pred_csv.stat().st_size <= 0 or summary_path.stat().st_size <= 0:
        raise SystemExit("expected non-empty outputs, but one or more artefacts are empty")

    print("eval_ok")
    print(f"output_dir={output_dir}")
    print(f"summary={summary_path}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
