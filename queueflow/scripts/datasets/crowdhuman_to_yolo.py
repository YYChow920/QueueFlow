from __future__ import annotations

import argparse
import json
import os
from dataclasses import dataclass
from pathlib import Path

import cv2


@dataclass(frozen=True)
class ConvertStats:
    images_total: int = 0
    images_missing: int = 0
    boxes_total: int = 0
    boxes_written: int = 0
    boxes_ignored: int = 0
    boxes_invalid: int = 0


def _clamp(v: float, lo: float, hi: float) -> float:
    return max(lo, min(hi, v))


def _yolo_line_from_xywh(x: float, y: float, w: float, h: float, *, img_w: int, img_h: int) -> str | None:
    if img_w <= 0 or img_h <= 0:
        return None

    # Clamp to image bounds
    x = _clamp(x, 0.0, float(img_w - 1))
    y = _clamp(y, 0.0, float(img_h - 1))
    w = _clamp(w, 0.0, float(img_w))
    h = _clamp(h, 0.0, float(img_h))

    if w <= 1.0 or h <= 1.0:
        return None

    xc = (x + w / 2.0) / float(img_w)
    yc = (y + h / 2.0) / float(img_h)
    wn = w / float(img_w)
    hn = h / float(img_h)

    # Final clamp (defensive)
    xc = _clamp(xc, 0.0, 1.0)
    yc = _clamp(yc, 0.0, 1.0)
    wn = _clamp(wn, 0.0, 1.0)
    hn = _clamp(hn, 0.0, 1.0)

    if wn <= 0.0 or hn <= 0.0:
        return None

    # YOLO format: class x_center y_center width height
    return f"0 {xc:.6f} {yc:.6f} {wn:.6f} {hn:.6f}"


def _should_ignore(gtbox: dict) -> bool:
    extra = gtbox.get("extra")
    if isinstance(extra, dict) and int(extra.get("ignore", 0)) == 1:
        return True
    return False


def _convert_split(
    *,
    split: str,
    images_dir: Path,
    annotation_path: Path,
    out_dir: Path,
    box_type: str,
    symlink_images: bool,
) -> ConvertStats:
    labels_dir = out_dir / "labels" / split
    images_out_dir = out_dir / "images" / split
    labels_dir.mkdir(parents=True, exist_ok=True)
    if symlink_images:
        images_out_dir.mkdir(parents=True, exist_ok=True)

    stats = ConvertStats()

    with annotation_path.open("r", encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if not line:
                continue

            try:
                obj = json.loads(line)
            except json.JSONDecodeError:
                continue

            image_id = obj.get("ID")
            if not isinstance(image_id, str):
                continue

            stats = ConvertStats(
                images_total=stats.images_total + 1,
                images_missing=stats.images_missing,
                boxes_total=stats.boxes_total,
                boxes_written=stats.boxes_written,
                boxes_ignored=stats.boxes_ignored,
                boxes_invalid=stats.boxes_invalid,
            )

            img_path = images_dir / image_id
            if not img_path.exists():
                stats = ConvertStats(
                    images_total=stats.images_total,
                    images_missing=stats.images_missing + 1,
                    boxes_total=stats.boxes_total,
                    boxes_written=stats.boxes_written,
                    boxes_ignored=stats.boxes_ignored,
                    boxes_invalid=stats.boxes_invalid,
                )
                continue

            img = cv2.imread(str(img_path))
            if img is None:
                stats = ConvertStats(
                    images_total=stats.images_total,
                    images_missing=stats.images_missing + 1,
                    boxes_total=stats.boxes_total,
                    boxes_written=stats.boxes_written,
                    boxes_ignored=stats.boxes_ignored,
                    boxes_invalid=stats.boxes_invalid,
                )
                continue

            img_h, img_w = img.shape[:2]

            gtboxes = obj.get("gtboxes", [])
            if not isinstance(gtboxes, list):
                continue

            yolo_lines: list[str] = []
            for gt in gtboxes:
                if not isinstance(gt, dict):
                    continue

                tag = gt.get("tag")
                if tag != "person":
                    continue

                stats = ConvertStats(
                    images_total=stats.images_total,
                    images_missing=stats.images_missing,
                    boxes_total=stats.boxes_total + 1,
                    boxes_written=stats.boxes_written,
                    boxes_ignored=stats.boxes_ignored,
                    boxes_invalid=stats.boxes_invalid,
                )

                if _should_ignore(gt):
                    stats = ConvertStats(
                        images_total=stats.images_total,
                        images_missing=stats.images_missing,
                        boxes_total=stats.boxes_total,
                        boxes_written=stats.boxes_written,
                        boxes_ignored=stats.boxes_ignored + 1,
                        boxes_invalid=stats.boxes_invalid,
                    )
                    continue

                box = gt.get(box_type)
                if not (
                    isinstance(box, list)
                    and len(box) == 4
                    and all(isinstance(v, (int, float)) for v in box)
                ):
                    stats = ConvertStats(
                        images_total=stats.images_total,
                        images_missing=stats.images_missing,
                        boxes_total=stats.boxes_total,
                        boxes_written=stats.boxes_written,
                        boxes_ignored=stats.boxes_ignored,
                        boxes_invalid=stats.boxes_invalid + 1,
                    )
                    continue

                x, y, w, h = (float(box[0]), float(box[1]), float(box[2]), float(box[3]))
                yolo_line = _yolo_line_from_xywh(x, y, w, h, img_w=img_w, img_h=img_h)
                if yolo_line is None:
                    stats = ConvertStats(
                        images_total=stats.images_total,
                        images_missing=stats.images_missing,
                        boxes_total=stats.boxes_total,
                        boxes_written=stats.boxes_written,
                        boxes_ignored=stats.boxes_ignored,
                        boxes_invalid=stats.boxes_invalid + 1,
                    )
                    continue

                yolo_lines.append(yolo_line)
                stats = ConvertStats(
                    images_total=stats.images_total,
                    images_missing=stats.images_missing,
                    boxes_total=stats.boxes_total,
                    boxes_written=stats.boxes_written + 1,
                    boxes_ignored=stats.boxes_ignored,
                    boxes_invalid=stats.boxes_invalid,
                )

            # Write label file (even if empty: helps debugging)
            label_path = labels_dir / (Path(image_id).stem + ".txt")
            label_path.write_text("\n".join(yolo_lines) + ("\n" if yolo_lines else ""), encoding="utf-8")

            if symlink_images:
                dst_img = images_out_dir / Path(image_id).name
                if not dst_img.exists():
                    try:
                        os.symlink(img_path.resolve(), dst_img)
                    except FileExistsError:
                        pass

    return stats


def _write_ultralytics_yaml(out_dir: Path) -> Path:
    yaml_path = out_dir / "crowdhuman.yaml"
    yaml_path.write_text(
        "\n".join(
            [
                "# Ultralytics dataset definition (generated)",
                f"path: {out_dir}",
                "train: images/train",
                "val: images/val",
                "nc: 1",
                "names: [person]",
                "",
            ]
        ),
        encoding="utf-8",
    )
    return yaml_path


def main() -> int:
    parser = argparse.ArgumentParser(description="Convert CrowdHuman odgt annotations to YOLO format")
    parser.add_argument("--images-dir", type=Path, required=True, help="Directory containing CrowdHuman jpg images")
    parser.add_argument("--annotation-train", type=Path, required=True, help="Path to annotation_train.odgt")
    parser.add_argument("--annotation-val", type=Path, required=True, help="Path to annotation_val.odgt")
    parser.add_argument("--out-dir", type=Path, required=True, help="Output dataset directory (YOLO structure)")
    parser.add_argument(
        "--box-type",
        choices=["fbox", "vbox", "hbox"],
        default="fbox",
        help="Which CrowdHuman box to use: fbox(full), vbox(visible), hbox(head)",
    )
    parser.add_argument(
        "--symlink-images",
        action="store_true",
        help="Create symlinks under out-dir/images/<split>/ pointing to original images",
    )
    args = parser.parse_args()

    images_dir = args.images_dir.expanduser().resolve()
    out_dir = args.out_dir.expanduser().resolve()

    if not images_dir.exists():
        raise SystemExit(f"images-dir not found: {images_dir}")

    out_dir.mkdir(parents=True, exist_ok=True)

    train_stats = _convert_split(
        split="train",
        images_dir=images_dir,
        annotation_path=args.annotation_train.expanduser().resolve(),
        out_dir=out_dir,
        box_type=args.box_type,
        symlink_images=bool(args.symlink_images),
    )
    val_stats = _convert_split(
        split="val",
        images_dir=images_dir,
        annotation_path=args.annotation_val.expanduser().resolve(),
        out_dir=out_dir,
        box_type=args.box_type,
        symlink_images=bool(args.symlink_images),
    )

    yaml_path = _write_ultralytics_yaml(out_dir)

    print("[QueueFlow] CrowdHuman -> YOLO conversion done")
    print(f"- out_dir: {out_dir}")
    print(f"- dataset_yaml: {yaml_path}")
    print(f"- train: images_total={train_stats.images_total} missing={train_stats.images_missing} boxes_written={train_stats.boxes_written}")
    print(f"- val:   images_total={val_stats.images_total} missing={val_stats.images_missing} boxes_written={val_stats.boxes_written}")

    return 0


if __name__ == "__main__":
    raise SystemExit(main())
