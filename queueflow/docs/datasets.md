# Public datasets for QueueFlow (training focus: person detection)

This project is designed to work without large, proprietary training datasets.
If you must fine-tune one component, the highest ROI is **person detection** (YOLO).

## Best single dataset: CrowdHuman

**Why:** CrowdHuman is specifically built for **dense crowds and heavy occlusion**, which matches the hardest failure mode for queue clips.

### Official download & terms

- Download page (official): https://www.crowdhuman.org/download.html
- Project page (overview): https://www.crowdhuman.org/

Key terms of use (from the official download page):
- Non-commercial research / educational use
- Do **not** distribute the images

QueueFlow does not ship CrowdHuman data. You download it yourself and keep it local.

### What you get

- Images (train split in multiple zip parts + val zip)
- Annotations: `annotation_train.odgt`, `annotation_val.odgt`
  - `odgt` is JSON-lines; each line includes an image id and its boxes
  - Boxes include: `fbox` (full body), `vbox` (visible), `hbox` (head)

## Optional complementary dataset: WiderPerson

- Info page: https://fmi-data-index.github.io/wider_person.html
- Includes dense pedestrian annotations and is listed under a non-commercial licence.

## Conversion to YOLO format (for Ultralytics)

Use the helper script:

- Script: `scripts/datasets/crowdhuman_to_yolo.py`

### Expected local layout (example)

You can store datasets anywhere outside the repo. Example:

- `~/datasets/crowdhuman/Images/` (jpg files)
- `~/datasets/crowdhuman/annotation_train.odgt`
- `~/datasets/crowdhuman/annotation_val.odgt`

### Convert

```bash
python scripts/datasets/crowdhuman_to_yolo.py \
  --images-dir ~/datasets/crowdhuman/Images \
  --annotation-train ~/datasets/crowdhuman/annotation_train.odgt \
  --annotation-val ~/datasets/crowdhuman/annotation_val.odgt \
  --out-dir ~/datasets/crowdhuman_yolo \
  --box-type fbox \
  --symlink-images
```

This generates:

- `~/datasets/crowdhuman_yolo/images/train/*.jpg` (symlinks)
- `~/datasets/crowdhuman_yolo/images/val/*.jpg` (symlinks)
- `~/datasets/crowdhuman_yolo/labels/train/*.txt`
- `~/datasets/crowdhuman_yolo/labels/val/*.txt`
- `~/datasets/crowdhuman_yolo/crowdhuman.yaml`

### Train (Ultralytics)

```bash
python -m ultralytics \
  yolo detect train \
  data=~/datasets/crowdhuman_yolo/crowdhuman.yaml \
  model=yolov8n.pt \
  imgsz=640 \
  epochs=50
```

Notes:
- Start with `yolov8n.pt` for iteration speed.
- After this, do a small domain-tune on your own mobile-clip frames (200–500 images).
