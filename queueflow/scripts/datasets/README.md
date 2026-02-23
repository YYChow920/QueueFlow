# Dataset helpers

This folder contains scripts that help you convert public datasets into formats suitable for QueueFlow experiments.

## CrowdHuman → YOLO

- Converter: `crowdhuman_to_yolo.py`
- Input:
  - `annotation_train.odgt`, `annotation_val.odgt` (JSON-lines)
  - An images directory containing the jpg files referenced by the odgt `ID` field
- Output:
  - YOLO labels (`labels/<split>/*.txt`)
  - Optional symlinked images (`images/<split>/*.jpg`)
  - An Ultralytics dataset yaml file (`crowdhuman.yaml`)

Example:

```bash
python scripts/datasets/crowdhuman_to_yolo.py \
  --images-dir ~/datasets/crowdhuman/Images \
  --annotation-train ~/datasets/crowdhuman/annotation_train.odgt \
  --annotation-val ~/datasets/crowdhuman/annotation_val.odgt \
  --out-dir ~/datasets/crowdhuman_yolo \
  --box-type fbox \
  --symlink-images
```
