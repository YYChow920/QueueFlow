from __future__ import annotations

import argparse
from pathlib import Path

import cv2

from ultralytics import YOLO


def _yolo_xyxy_to_line(x1: float, y1: float, x2: float, y2: float, *, img_w: int, img_h: int) -> str | None:
    w = max(0.0, x2 - x1)
    h = max(0.0, y2 - y1)
    if w <= 1.0 or h <= 1.0:
        return None
    xc = (x1 + x2) / 2.0 / float(img_w)
    yc = (y1 + y2) / 2.0 / float(img_h)
    wn = w / float(img_w)
    hn = h / float(img_h)
    xc = max(0.0, min(1.0, xc))
    yc = max(0.0, min(1.0, yc))
    wn = max(0.0, min(1.0, wn))
    hn = max(0.0, min(1.0, hn))
    if wn <= 0.0 or hn <= 0.0:
        return None
    return f"0 {xc:.6f} {yc:.6f} {wn:.6f} {hn:.6f}"


def main() -> int:
    parser = argparse.ArgumentParser(description="Auto-label exported frames with a YOLO detector")
    parser.add_argument("--frames-dir", type=Path, required=True, help="Directory containing frames/*.jpg")
    parser.add_argument("--out-labels-dir", type=Path, required=True, help="Output directory for YOLO labels")
    parser.add_argument("--weights", type=str, default="yolov8n.pt", help="Weights path or model name")
    parser.add_argument("--conf", type=float, default=0.25)
    args = parser.parse_args()

    frames_dir = args.frames_dir.expanduser().resolve()
    out_labels_dir = args.out_labels_dir.expanduser().resolve()
    out_labels_dir.mkdir(parents=True, exist_ok=True)

    exts = {".jpg", ".jpeg", ".png"}
    images = [p for p in sorted(frames_dir.rglob("*")) if p.suffix.lower() in exts]
    if not images:
        raise SystemExit(f"No images found under: {frames_dir}")

    model = YOLO(args.weights)

    labeled = 0
    for img_path in images:
        img = cv2.imread(str(img_path))
        if img is None:
            continue
        img_h, img_w = img.shape[:2]
        img_rgb = img[:, :, ::-1]

        results = model.predict(img_rgb, conf=float(args.conf), verbose=False)
        if not results or results[0].boxes is None:
            pred_lines: list[str] = []
        else:
            b = results[0].boxes
            xyxy = b.xyxy.cpu().numpy()
            cls = b.cls.cpu().numpy().astype(int)
            pred_lines = []
            for (x1, y1, x2, y2), c in zip(xyxy, cls, strict=False):
                if int(c) != 0:
                    continue
                line = _yolo_xyxy_to_line(float(x1), float(y1), float(x2), float(y2), img_w=img_w, img_h=img_h)
                if line is not None:
                    pred_lines.append(line)

        out_path = out_labels_dir / (img_path.stem + ".txt")
        out_path.write_text("\n".join(pred_lines) + ("\n" if pred_lines else ""), encoding="utf-8")
        labeled += 1

    print("[QueueFlow] Auto-label done")
    print(f"- frames_dir: {frames_dir}")
    print(f"- out_labels_dir: {out_labels_dir}")
    print(f"- weights: {args.weights}")
    print(f"- conf: {args.conf}")
    print(f"- images_labeled: {labeled}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
