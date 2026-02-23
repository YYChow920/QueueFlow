from __future__ import annotations

import argparse
import csv
import json
import math
import time
import sys
from dataclasses import dataclass
from pathlib import Path

# Allow running from repo root
sys.path.append(str(Path(__file__).resolve().parents[1] / "src"))

import cv2

from utils.config import load_config
from utils.logging import error, info, setup_logging
from vision.detector import YOLOv8PersonDetector
from vision.roi import point_in_polygon


def _repo_relative_path(path: Path) -> str:
    repo_root = Path(__file__).resolve().parents[1]
    try:
        return path.resolve().relative_to(repo_root).as_posix()
    except Exception:
        return str(path)


@dataclass(frozen=True)
class EvalRow:
    image_file: str
    timestamp_s: float
    frame_index: int
    gt: int
    pred: int
    abs_error: int
    abs_pct_error: float | None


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


def _mape(values: list[EvalRow]) -> float | None:
    apes = [r.abs_pct_error for r in values if r.abs_pct_error is not None]
    if not apes:
        return None
    return sum(apes) / len(apes)


def main() -> int:
    parser = argparse.ArgumentParser(description="Evaluate ROI occupancy vs manual labels")
    parser.add_argument("--config", required=True)
    parser.add_argument(
        "--labels",
        default=None,
        help="Path to manual_labels.csv (default: output_dir/annotations/<video_id>/manual_labels.csv)",
    )
    parser.add_argument("--model", default="yolov8n.pt")
    parser.add_argument("--conf", type=float, default=0.25)
    args = parser.parse_args()

    setup_logging()

    try:
        cfg = load_config(args.config)
        video_id = cfg.input_video_path.stem

        base_dir = cfg.output_dir / "annotations" / video_id
        labels_path = Path(args.labels).expanduser() if args.labels else (base_dir / "manual_labels.csv")
        if not labels_path.exists():
            raise FileNotFoundError(
                f"manual_labels.csv not found: {labels_path}. Run scripts/04_sample_annotation_frames.py first."
            )

        # Load labels
        rows_raw: list[dict[str, str]] = []
        with labels_path.open("r", encoding="utf-8", newline="") as f:
            reader = csv.DictReader(f)
            required = {"image_file", "timestamp_s", "frame_index", "roi_occupancy_manual"}
            if reader.fieldnames is None or not required.issubset(set(reader.fieldnames)):
                raise ValueError(f"manual_labels.csv must contain columns: {sorted(required)}")
            for r in reader:
                rows_raw.append(r)

        # Keep only rows with ground truth filled
        labeled: list[dict[str, str]] = []
        skipped_empty = 0
        for r in rows_raw:
            if (r.get("roi_occupancy_manual") or "").strip() == "":
                skipped_empty += 1
                continue
            labeled.append(r)

        if not labeled:
            raise ValueError("No labeled rows found (roi_occupancy_manual is empty for all rows)")

        detector = YOLOv8PersonDetector(model_name=args.model, conf_threshold=float(args.conf))

        eval_rows: list[EvalRow] = []
        start_t = time.perf_counter()

        for r in labeled:
            ts = _safe_float(r["timestamp_s"])
            fi = _safe_int(r["frame_index"])
            gt = _safe_int(r["roi_occupancy_manual"])

            img_rel = r["image_file"]
            img_path = (labels_path.parent / img_rel).resolve()
            if not img_path.exists():
                # fallback: relative to base_dir
                img_path = (base_dir / img_rel).resolve()
            if not img_path.exists():
                raise FileNotFoundError(f"Image file not found: {img_rel}")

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

            abs_err = abs(pred - gt)
            ape = None if gt == 0 else abs_err / float(gt)

            eval_rows.append(
                EvalRow(
                    image_file=str(img_rel),
                    timestamp_s=ts,
                    frame_index=fi,
                    gt=gt,
                    pred=pred,
                    abs_error=abs_err,
                    abs_pct_error=ape,
                )
            )

        elapsed = time.perf_counter() - start_t
        n = len(eval_rows)
        mae = sum(r.abs_error for r in eval_rows) / n
        mape = _mape(eval_rows)
        rmse = math.sqrt(sum((r.pred - r.gt) ** 2 for r in eval_rows) / n)

        out_dir = cfg.output_dir / "eval"
        out_dir.mkdir(parents=True, exist_ok=True)
        details_csv = out_dir / f"vision_eval_details_{video_id}.csv"
        summary_json = out_dir / f"vision_eval_summary_{video_id}.json"

        with details_csv.open("w", newline="", encoding="utf-8") as f:
            writer = csv.DictWriter(
                f,
                fieldnames=[
                    "image_file",
                    "timestamp_s",
                    "frame_index",
                    "roi_occupancy_manual",
                    "roi_occupancy_pred",
                    "abs_error",
                    "abs_pct_error",
                ],
            )
            writer.writeheader()
            for row in eval_rows:
                writer.writerow(
                    {
                        "image_file": row.image_file,
                        "timestamp_s": f"{row.timestamp_s:.3f}",
                        "frame_index": str(row.frame_index),
                        "roi_occupancy_manual": str(row.gt),
                        "roi_occupancy_pred": str(row.pred),
                        "abs_error": str(row.abs_error),
                        "abs_pct_error": "" if row.abs_pct_error is None else f"{row.abs_pct_error:.6f}",
                    }
                )

        summary = {
            "video_id": video_id,
            "labels_path": _repo_relative_path(labels_path),
            "n_rows_total": len(rows_raw),
            "n_rows_labeled": n,
            "n_rows_skipped_empty": skipped_empty,
            "model": str(args.model),
            "conf_threshold": float(args.conf),
            "resize_width": cfg.resize_width,
            "window_note": "This evaluation counts YOLO detections inside ROI on sampled frames (no tracking across frames).",
            "metrics": {
                "mae": float(mae),
                "rmse": float(rmse),
                "mape_excluding_gt_zero": None if mape is None else float(mape),
            },
            "runtime": {
                "elapsed_s": float(elapsed),
                "images_per_s": float(n / elapsed) if elapsed > 0 else None,
            },
            "artefacts": {
                "details_csv": _repo_relative_path(details_csv),
                "summary_json": _repo_relative_path(summary_json),
            },
        }
        summary_json.write_text(json.dumps(summary, ensure_ascii=False, indent=2), encoding="utf-8")

        info(
            "vision_eval_done",
            video_id=video_id,
            labeled=n,
            mae=round(mae, 4),
            rmse=round(rmse, 4),
            mape=None if mape is None else round(mape, 6),
            details_csv=str(details_csv),
            summary_json=str(summary_json),
        )
        print(f"[QueueFlow] Vision eval summary: {summary_json}")
        print(f"[QueueFlow] Vision eval details: {details_csv}")
        return 0

    except Exception as e:  # noqa: BLE001
        error("vision_eval_failed", error=str(e))
        print(f"[QueueFlow] ERROR: {e}", file=sys.stderr)
        return 2


if __name__ == "__main__":
    raise SystemExit(main())
