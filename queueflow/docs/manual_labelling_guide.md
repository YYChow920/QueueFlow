# Manual occupancy labelling guide (surrogate clip)

This guide explains how to fill `roi_occupancy_manual` in the sampled annotation CSV for the **surrogate/demo** handheld clip run (currently `mobile_cam1.webm`, sourced from the public `voa_queue` asset).

Scope / non-goals:
- Manual only: **do not** auto-fill counts; **do not** use placeholder/fake values.
- This is for unlocking P10.4 (detector gate eval) with a **partial gate** (N=50–100) or a **full gate** (N=200).

## What you will label
You should already have:
- Frames folder: `data/processed/mobile_cam1/annotations/mobile_cam1/frames/`
- Labels CSV (template): `data/processed/mobile_cam1/annotations/mobile_cam1/manual_labels_real.csv`

Each row corresponds to one sampled frame image.

Columns:
- `image_file`: relative path to the frame image under the annotation folder
- `timestamp_s`: timestamp in seconds
- `roi_occupancy_manual`: **you fill this** with an integer count
- `queue_state`, `notes`: optional (free text)

## Quick start (recommended workflow)
1) (Optional) Print paths + tips:
   ```bash
   python scripts/12_open_annotation_folder.py --config configs/mobile_cam1.yaml
   ```
2) Open the frames folder in Finder:
   - `data/processed/mobile_cam1/annotations/mobile_cam1/frames/`
3) Open `manual_labels_real.csv` in a spreadsheet editor:
   - Excel / Numbers / Google Sheets (import CSV)
4) Label **at least 50–100 rows** first (partial gate). Ideally label all 200 rows.

Labeling strategy suggestions:
- **Partial gate (fast):** label the first 50–100 rows.
- **More representative:** label 50–100 rows spread across the entire clip (e.g., every 2nd/3rd/4th row).

## Counting rules (be consistent)
You are counting **people within the ROI** as defined by the current config (`configs/mobile_cam1.yaml` → `roi_polygon`). Because you are labeling from still frames (no GUI polygon overlay), you must use a consistent visual rule.

Recommended rule (simple and repeatable):
- Count a person **if the center of their torso** (approximate chest/upper-body center) appears to be inside the ROI.

Edge cases:
- Partial body at ROI boundary: include **only if** torso-center looks inside ROI.
- Only a hand/arm visible: **do not count**.
- Heavy occlusion: count distinct individuals as best as you can; if uncertain, add a short note in `notes` (e.g., `"occluded; estimate"`).
- Strollers/bags: **do not count**.

Format requirements:
- `roi_occupancy_manual` must be an **integer** (0, 1, 2, …).
- Leave the cell **blank** if you intentionally skip a row.
- No decimals, no ranges.

## Quality checks before saving
- No negative values.
- No obvious typos (e.g., `100` when typical is 0–30).
- If you changed ROI/lines since sampling, **do not resample** yet; keep labels consistent with the ROI used during gate eval. (If you want to change ROI, do it as a separate run with a new output_dir.)

## Minimum requirement to unblock gate eval (P10.4)
To run a meaningful gate eval:
- Fill **>= 50 labeled rows** (non-empty `roi_occupancy_manual`).
- Prefer **>= 100** for a more stable estimate.
- Full: **200** rows.

## Next step after labeling
Once you have enough non-empty labels, proceed to P10.4 (gate eval). The gate eval will compare detector weights against your manual labels and produce MAE/MAPE.
