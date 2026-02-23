from __future__ import annotations

import argparse
import random
from pathlib import Path

import cv2


def _load_yolo_labels(label_path: Path, *, img_w: int, img_h: int) -> list[tuple[int, int, int, int]]:
    if not label_path.exists():
        return []

    boxes: list[tuple[int, int, int, int]] = []
    for line in label_path.read_text(encoding="utf-8").splitlines():
        line = line.strip()
        if not line:
            continue
        parts = line.split()
        if len(parts) != 5:
            continue
        try:
            cls = int(float(parts[0]))
            xc = float(parts[1])
            yc = float(parts[2])
            w = float(parts[3])
            h = float(parts[4])
        except ValueError:
            continue

        # Convert normalized xywh -> pixel xyxy
        x1 = int(round((xc - w / 2.0) * img_w))
        y1 = int(round((yc - h / 2.0) * img_h))
        x2 = int(round((xc + w / 2.0) * img_w))
        y2 = int(round((yc + h / 2.0) * img_h))

        x1 = max(0, min(img_w - 1, x1))
        y1 = max(0, min(img_h - 1, y1))
        x2 = max(0, min(img_w - 1, x2))
        y2 = max(0, min(img_h - 1, y2))

        if x2 <= x1 or y2 <= y1:
            continue
        if cls != 0:
            # For QueueFlow we focus on class 0 person
            continue

        boxes.append((x1, y1, x2, y2))

    return boxes


def main() -> int:
    parser = argparse.ArgumentParser(description="Preview YOLO labels by drawing boxes on images")
    parser.add_argument("--images-dir", type=Path, required=True)
    parser.add_argument("--labels-dir", type=Path, required=True)
    parser.add_argument("--out-dir", type=Path, required=True)
    parser.add_argument("--sample", type=int, default=20)
    parser.add_argument("--seed", type=int, default=0)
    args = parser.parse_args()

    images_dir = args.images_dir.expanduser().resolve()
    labels_dir = args.labels_dir.expanduser().resolve()
    out_dir = args.out_dir.expanduser().resolve()
    out_dir.mkdir(parents=True, exist_ok=True)

    exts = {".jpg", ".jpeg", ".png"}
    images = [p for p in images_dir.rglob("*") if p.suffix.lower() in exts]
    if not images:
        raise SystemExit(f"No images found under: {images_dir}")

    rng = random.Random(args.seed)
    k = min(max(1, int(args.sample)), len(images))
    sampled = rng.sample(images, k=k)

    written = 0
    for img_path in sampled:
        img = cv2.imread(str(img_path))
        if img is None:
            continue
        h, w = img.shape[:2]

        label_path = labels_dir / (img_path.stem + ".txt")
        boxes = _load_yolo_labels(label_path, img_w=w, img_h=h)

        for (x1, y1, x2, y2) in boxes:
            cv2.rectangle(img, (x1, y1), (x2, y2), (0, 255, 0), 2)

        rel_name = img_path.name
        out_path = out_dir / rel_name
        cv2.imwrite(str(out_path), img)
        written += 1

    print("[QueueFlow] Preview written")
    print(f"- images_dir: {images_dir}")
    print(f"- labels_dir: {labels_dir}")
    print(f"- out_dir: {out_dir}")
    print(f"- sampled: {k}")
    print(f"- written: {written}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
