# Detector Fine-tuning Playbook (QueueFlow)

QueueFlow is designed to work without large, proprietary datasets.
If you choose to fine-tune one component, fine-tune **person detection**.

This playbook is **portable** (no machine-specific absolute paths) and **reproducible**.

## 0) Licensing / governance (important)

- Do **not** commit any third-party dataset images into this repo.
- CrowdHuman terms (official): non-commercial research/education and **do not distribute images**.
  - https://www.crowdhuman.org/download.html

## 1) CrowdHuman → YOLO conversion (smoke test)

### 1.1 Local folder layout (example)

Put CrowdHuman outside the repo, e.g.:

- `~/datasets/crowdhuman/Images/` (jpg files)
- `~/datasets/crowdhuman/annotation_train.odgt`
- `~/datasets/crowdhuman/annotation_val.odgt`

### 1.2 Convert

```bash
python scripts/datasets/crowdhuman_to_yolo.py \
  --images-dir ~/datasets/crowdhuman/Images \
  --annotation-train ~/datasets/crowdhuman/annotation_train.odgt \
  --annotation-val ~/datasets/crowdhuman/annotation_val.odgt \
  --out-dir ~/datasets/crowdhuman_yolo \
  --box-type fbox \
  --symlink-images
```

### 1.3 Visual sanity check labels

```bash
python scripts/11_preview_yolo_labels.py \
  --images-dir ~/datasets/crowdhuman_yolo/images/train \
  --labels-dir ~/datasets/crowdhuman_yolo/labels/train \
  --out-dir ~/datasets/crowdhuman_yolo/preview_train \
  --sample 20
```

Acceptance:
- Boxes align with people (roughly) on sampled images.

## 2) Fine-tune with Ultralytics (CrowdHuman)

Example training command:

```bash
python -m ultralytics \
  yolo detect train \
  data=~/datasets/crowdhuman_yolo/crowdhuman.yaml \
  model=yolov8n.pt \
  imgsz=640 \
  epochs=50 \
  batch=16 \
  device=auto
```

Notes:
- Use a smaller model first (`yolov8n.pt`) for iteration speed.
- Keep the resulting `best.pt` locally (or git-lfs if you really must).

### 2.1 Write a small JSON summary (thesis-friendly)

After training, Ultralytics writes a run directory like `runs/detect/train`.

Create a minimal summary JSON you can cite in your report:

```bash
python scripts/15_summarize_ultralytics_run.py \
  --run-dir runs/detect/train \
  --out-json data/processed/eval/crowdhuman_trainlog.json
```

## 3) Domain tune on your own mobile-clip frames

Recommended workflow (fastest):
1) Export frames from a real mobile clip (every 1–2 seconds)
2) Auto-label with your current best detector weights
3) Fix labels in a labeling tool (CVAT/Label Studio/Roboflow/etc.)
4) Fine-tune again on the domain dataset

(Implementation scripts are added in Phase P9.4.)

## 4) KPI gate (MAE/MAPE) to justify adoption

Use the same manual ROI-occupancy labels and compare different weights.
Output should be a JSON + CSV table that you can cite in the thesis.

(Implementation script is added in Phase P9.5.)
