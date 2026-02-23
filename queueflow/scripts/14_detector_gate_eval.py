from __future__ import annotations

import argparse
import csv
import json
import math
import time
from dataclasses import dataclass
from pathlib import Path

import cv2

# Allow running from repo root
import sys
from pathlib import Path as _Path

sys.path.append(str(_Path(__file__).resolve().parents[1] / "src"))

from utils.config import load_config
from vision.detector import YOLOv8PersonDetector
from vision.roi import point_in_polygon


@dataclass(frozen=True)
class EvalRow:
    weight_label: str
    image_file: str
    timestamp_s: float
    frame_index: int
    gt: int
    pred: int


def _safe_int(value: str) -> int:
    v = value.strip()
    if v == "":
        raise ValueError("empty")
    return int(v)


def _safe_float(value: str) -> float:
    v = value.strip()
    if v == "":
        raise ValueError("empty")
    return float(v)


def _bbox_center(xyxy) -> tuple[float, float]:
    x1, y1, x2, y2 = [float(v) for v in xyxy]
    return ((x1 + x2) / 2.0, (y1 + y2) / 2.0)


def _resize_keep_aspect(frame_bgr, resize_width: int | None):
    if resize_width is None:
        return frame_bgr
    h, w = frame_bgr.shape[:2]
    if w == resize_width:
        return frame_bgr
    scale = resize_width / float(w)
    new_h = max(1, int(round(h * scale)))
    return cv2.resize(frame_bgr, (resize_width, new_h), interpolation=cv2.INTER_LINEAR)


def _metrics(rows: list[EvalRow]) -> dict:
    if not rows:
        return {"n": 0, "mae": None, "rmse": None, "mape_excluding_gt_zero": None}

    n = len(rows)
    abs_err = [abs(r.pred - r.gt) for r in rows]
    mae = sum(abs_err) / n
    rmse = math.sqrt(sum((r.pred - r.gt) ** 2 for r in rows) / n)

    apes = [abs(r.pred - r.gt) / float(r.gt) for r in rows if r.gt != 0]
    mape = None if not apes else sum(apes) / len(apes)

    return {
        "n": n,
        "mae": float(mae),
        "rmse": float(rmse),
        "mape_excluding_gt_zero": None if mape is None else float(mape),
    }


def _load_manual_labels(labels_path: Path, *, base_dir: Path) -> list[dict[str, str]]:
    rows_raw: list[dict[str, str]] = []
    with labels_path.open("r", encoding="utf-8", newline="") as f:
        reader = csv.DictReader(f)
        required = {"image_file", "timestamp_s", "frame_index", "roi_occupancy_manual"}
        if reader.fieldnames is None or not required.issubset(set(reader.fieldnames)):
            raise ValueError(f"manual_labels.csv must contain columns: {sorted(required)}")
        for r in reader:
            rows_raw.append(r)

    labeled = [r for r in rows_raw if (r.get("roi_occupancy_manual") or "").strip() != ""]
    if not labeled:
        raise ValueError("No labeled rows found (roi_occupancy_manual is empty for all rows)")

    # Resolve files now to fail early
    for r in labeled:
        img_rel = r["image_file"]
        p = (labels_path.parent / img_rel).resolve()
        if not p.exists():
            p = (base_dir / img_rel).resolve()
        if not p.exists():
            raise FileNotFoundError(f"Image file not found: {img_rel}")

    return labeled


def _parse_weights_arg(values: list[str]) -> list[tuple[str, str]]:
    parsed: list[tuple[str, str]] = []
    for v in values:
        # format: label=weights
        if "=" in v:
            label, w = v.split("=", 1)
            label = label.strip()
            w = w.strip()
        else:
            label = Path(v).stem
            w = v.strip()
        if not label:
            label = Path(w).stem
        parsed.append((label, w))
    return parsed


def main() -> int:
    parser = argparse.ArgumentParser(description="KPI gate: compare ROI occupancy MAE/MAPE across detector weights")
    parser.add_argument("--config", required=True, help="QueueFlow YAML config (ROI + resize_width)")
    parser.add_argument(
        "--labels",
        default=None,
        help="Path to manual_labels.csv (default: output_dir/annotations/<video_id>/manual_labels.csv)",
    )
    parser.add_argument(
        "--weights",
        action="append",
        required=True,
        help="Repeatable. Format: label=weights_path (or just weights_path)",
    )
    parser.add_argument("--conf", type=float, default=0.25)
    parser.add_argument("--out-json", type=Path, default=None)
    parser.add_argument("--out-csv", type=Path, default=None)
    args = parser.parse_args()

    cfg = load_config(args.config)
    video_id = cfg.input_video_path.stem

    base_dir = cfg.output_dir / "annotations" / video_id
    labels_path = Path(args.labels).expanduser() if args.labels else (base_dir / "manual_labels.csv")
    if not labels_path.exists():
        raise FileNotFoundError(
            f"manual_labels.csv not found: {labels_path}. Run scripts/04_sample_annotation_frames.py first."
        )

    labeled = _load_manual_labels(labels_path, base_dir=base_dir)
    weights_list = _parse_weights_arg(list(args.weights))

    eval_dir = (cfg.output_dir / "eval").resolve()
    eval_dir.mkdir(parents=True, exist_ok=True)

    out_json = args.out_json.expanduser().resolve() if args.out_json else (eval_dir / "detector_gate_comparison.json")
    out_csv = args.out_csv.expanduser().resolve() if args.out_csv else (eval_dir / "detector_gate_table.csv")

    all_rows: list[EvalRow] = []
    per_weight_metrics: dict[str, dict] = {}

    start_t = time.perf_counter()

    for label, weights in weights_list:
        detector = YOLOv8PersonDetector(model_name=weights, conf_threshold=float(args.conf))

        rows_for_weight: list[EvalRow] = []
        for r in labeled:
            ts = _safe_float(r["timestamp_s"])
            fi = _safe_int(r["frame_index"])
            gt = _safe_int(r["roi_occupancy_manual"])

            img_rel = r["image_file"]
            img_path = (labels_path.parent / img_rel).resolve()
            if not img_path.exists():
                img_path = (base_dir / img_rel).resolve()

            frame = cv2.imread(str(img_path))
            if frame is None:
                raise ValueError(f"Failed to read image: {img_path}")

            frame = _resize_keep_aspect(frame, cfg.resize_width)

            det = detector.detect(frame)
            pred = 0
            for xyxy in det.xyxy:
                c = _bbox_center(xyxy)
                if point_in_polygon(c, cfg.roi_polygon):
                    pred += 1

            row = EvalRow(
                weight_label=label,
                image_file=str(img_rel),
                timestamp_s=ts,
                frame_index=fi,
                gt=gt,
                pred=pred,
            )
            rows_for_weight.append(row)
            all_rows.append(row)

        per_weight_metrics[label] = _metrics(rows_for_weight)

    elapsed = time.perf_counter() - start_t

    # Comparison vs baseline (first weight entry)
    baseline_label = weights_list[0][0] if weights_list else None
    comparison: dict[str, dict] = {}
    if baseline_label and per_weight_metrics.get(baseline_label, {}).get("mae") is not None:
        base_mae = float(per_weight_metrics[baseline_label]["mae"])
        base_mape = per_weight_metrics[baseline_label]["mape_excluding_gt_zero"]
        for label, m in per_weight_metrics.items():
            rel: dict[str, float | None] = {}
            mae = m.get("mae")
            if mae is not None and base_mae > 0:
                rel["mae_improvement_frac"] = (base_mae - float(mae)) / base_mae
            else:
                rel["mae_improvement_frac"] = None

            mape = m.get("mape_excluding_gt_zero")
            if base_mape is not None and mape is not None and float(base_mape) > 0:
                rel["mape_improvement_frac"] = (float(base_mape) - float(mape)) / float(base_mape)
            else:
                rel["mape_improvement_frac"] = None

            comparison[label] = rel

    payload = {
        "video_id": video_id,
        "config": str(Path(args.config)),
        "labels_path": str(labels_path),
        "conf_threshold": float(args.conf),
        "weights": [{"label": lbl, "weights": w} for (lbl, w) in weights_list],
        "metrics_by_weight": per_weight_metrics,
        "comparison_vs_first": {
            "baseline_label": baseline_label,
            "improvements": comparison,
        },
        "runtime": {
            "elapsed_s": float(elapsed),
            "images": int(len(labeled)),
            "weights_compared": int(len(weights_list)),
        },
        "outputs": {
            "out_json": str(out_json),
            "out_csv": str(out_csv),
        },
    }

    out_json.write_text(json.dumps(payload, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")

    with out_csv.open("w", encoding="utf-8", newline="") as f:
        writer = csv.DictWriter(
            f,
            fieldnames=[
                "weight_label",
                "n",
                "mae",
                "rmse",
                "mape_excluding_gt_zero",
                "mae_improvement_frac_vs_first",
                "mape_improvement_frac_vs_first",
            ],
        )
        writer.writeheader()

        for label, m in per_weight_metrics.items():
            imp = comparison.get(label, {})
            writer.writerow(
                {
                    "weight_label": label,
                    "n": m.get("n"),
                    "mae": m.get("mae"),
                    "rmse": m.get("rmse"),
                    "mape_excluding_gt_zero": m.get("mape_excluding_gt_zero"),
                    "mae_improvement_frac_vs_first": imp.get("mae_improvement_frac"),
                    "mape_improvement_frac_vs_first": imp.get("mape_improvement_frac"),
                }
            )

    print("[QueueFlow] Detector gate eval done")
    print(f"- out_json: {out_json}")
    print(f"- out_csv: {out_csv}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
