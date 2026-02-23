from __future__ import annotations

import argparse
import json
import math
import sys
from datetime import datetime, timezone
from pathlib import Path

# Allow running from repo root
sys.path.append(str(Path(__file__).resolve().parents[1] / "src"))

from mot.mot17 import read_seqinfo
from mot.mot_challenge import MotChallengeRow, format_mot_challenge_row


def _now_iso() -> str:
    return datetime.now(timezone.utc).isoformat()


def _resolve_seq_dir(mot_root: Path, sequence: str) -> Path:
    mot_root = mot_root.resolve()

    # Accept both direct root-with-train and mot_root/extracted or nested extracted roots.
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


def _iter_img_paths(img_dir: Path, *, max_frames: int | None) -> list[Path]:
    paths = sorted(img_dir.glob("*.jpg"))
    if not paths:
        # Some builds may store pngs.
        paths = sorted(img_dir.glob("*.png"))
    if max_frames is not None:
        paths = paths[: int(max_frames)]
    return paths


def _frame_index_from_filename(path: Path) -> int:
    # MOT17 frames are usually 000001.jpg etc.
    try:
        return int(path.stem)
    except Exception:
        raise ValueError(f"unexpected frame filename: {path.name}")


def _safe_float(x: object) -> float:
    try:
        v = float(x)
    except Exception:
        return math.nan
    return v


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="QueueFlow P12.3: run Ultralytics YOLO tracking on MOT17 image sequence")
    parser.add_argument("--sequence", default="MOT17-02-SDP")
    parser.add_argument("--mot_root", default="data/raw_datasets/mot17_full/")
    parser.add_argument("--weights", default="yolov8n.pt")
    parser.add_argument("--tracker", default="botsort.yaml")
    parser.add_argument("--conf", type=float, default=0.25)
    parser.add_argument("--iou", type=float, default=0.7)
    parser.add_argument("--max-frames", type=int, default=200)
    parser.add_argument("--device", default=None)
    args = parser.parse_args(argv)

    seq = str(args.sequence)
    mot_root = Path(args.mot_root).resolve()

    seq_dir = _resolve_seq_dir(mot_root, seq)
    img_dir = (seq_dir / "img1").resolve()
    if not img_dir.exists():
        raise SystemExit(f"img1/ not found: {img_dir}")

    seqinfo = read_seqinfo(seq_dir)
    _ = seqinfo  # reserved; present for debug completeness

    img_paths = _iter_img_paths(img_dir, max_frames=(None if args.max_frames is None else int(args.max_frames)))
    if not img_paths:
        raise SystemExit(f"no images found under: {img_dir}")

    out_dir = (Path("data/processed/mot17_full_eval") / seq).resolve()
    out_dir.mkdir(parents=True, exist_ok=True)
    pred_path = (out_dir / "preds_ultralytics.txt").resolve()
    manifest_path = (out_dir / "run_ultralytics_manifest.json").resolve()

    try:
        from ultralytics import YOLO
    except Exception as e:
        print("Ultralytics is not available in this environment.")
        print("Install dependencies in your active Python environment:")
        print("  python -m pip install -r requirements.txt")
        print(f"error: {e}")
        return 2

    model = YOLO(str(Path(args.weights).resolve() if Path(args.weights).exists() else args.weights))

    # NOTE: We use per-image tracking to keep scope minimal and predictable.
    # Ultralytics keeps track IDs within a single .track call; for a list of images,
    # persist=True should carry IDs across frames.
    track_kwargs: dict[str, object] = {
        "source": [str(p) for p in img_paths],
        "tracker": str(args.tracker),
        "conf": float(args.conf),
        "iou": float(args.iou),
        "persist": True,
        "verbose": False,
        "stream": False,
    }
    if args.device is not None:
        track_kwargs["device"] = str(args.device)

    results = model.track(**track_kwargs)

    lines: list[str] = []
    frames_processed = 0

    # Ultralytics returns a list of Results aligned with input list.
    for img_path, r in zip(img_paths, results):
        frame_idx = _frame_index_from_filename(Path(img_path))
        frames_processed += 1

        boxes = getattr(r, "boxes", None)
        if boxes is None:
            continue

        # Boxes fields are torch tensors; use .cpu().numpy() where possible.
        xywh = getattr(boxes, "xywh", None)
        ids = getattr(boxes, "id", None)
        confs = getattr(boxes, "conf", None)
        clss = getattr(boxes, "cls", None)

        if xywh is None or ids is None:
            continue

        xywh_np = xywh.cpu().numpy() if hasattr(xywh, "cpu") else xywh
        ids_np = ids.cpu().numpy() if hasattr(ids, "cpu") else ids
        conf_np = confs.cpu().numpy() if (confs is not None and hasattr(confs, "cpu")) else confs
        cls_np = clss.cpu().numpy() if (clss is not None and hasattr(clss, "cpu")) else clss

        for i in range(len(xywh_np)):
            # Filter to person class (COCO=0) when cls is available.
            if cls_np is not None:
                cls_i = int(cls_np[i])
                if cls_i != 0:
                    continue

            x_c, y_c, w, h = xywh_np[i]
            tid = int(ids_np[i])
            conf = 1.0
            if conf_np is not None:
                c = _safe_float(conf_np[i])
                if math.isfinite(c):
                    conf = float(c)

            bb_left = float(x_c - 0.5 * w)
            bb_top = float(y_c - 0.5 * h)

            row = MotChallengeRow(
                frame=frame_idx,
                track_id=tid,
                bb_left=bb_left,
                bb_top=bb_top,
                bb_width=float(w),
                bb_height=float(h),
                conf=float(conf),
            )
            lines.append(format_mot_challenge_row(row))

    pred_path.write_text("\n".join(lines) + "\n", encoding="utf-8")

    manifest = {
        "created_at": _now_iso(),
        "sequence": seq,
        "mot_root": str(mot_root),
        "weights": str(args.weights),
        "tracker": str(args.tracker),
        "conf": float(args.conf),
        "iou": float(args.iou),
        "max_frames": (None if args.max_frames is None else int(args.max_frames)),
        "device": (None if args.device is None else str(args.device)),
        "frames_processed": int(frames_processed),
        "pred_path": str(pred_path),
    }
    manifest_path.write_text(json.dumps(manifest, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")

    if pred_path.stat().st_size <= 0:
        raise SystemExit("expected non-empty preds_ultralytics.txt but it is empty")

    print("track_ok")
    print(f"sequence={seq}")
    print(f"frames_processed={frames_processed}")
    print(f"preds={pred_path}")
    print(f"manifest={manifest_path}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
