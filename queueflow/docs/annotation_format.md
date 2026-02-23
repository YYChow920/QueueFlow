# Vision Ground Truth Annotation Format

本專案 Phase 3 的目標是建立 **最小但可辯護** 的 ground truth，用來評估 vision 的 ROI occupancy。

## 1) 產出物
當你跑完抽幀腳本後，你會得到：
- `data/processed/annotations/<video_id>/frames/*.jpg`
- `data/processed/annotations/<video_id>/manual_labels.csv`

## 2) `manual_labels.csv` 欄位
CSV 欄位如下：
- `image_file`：相對於 `data/processed/annotations/<video_id>/` 的圖片路徑
- `timestamp_s`：該張圖片對應的影片秒數
- `frame_index`：該張圖片對應的 frame index
- `roi_occupancy_manual`（必填）：你人工數出的 ROI 內人數（整數）
- `queue_state`（選填）：你可自行定義的狀態，例如 `SPARSE`/`DENSE`/`MOVING`/`CONGESTED`
- `notes`（選填）：任何備註（遮擋、背光、ROI 邊界不確定等）

## 3) 計數規則（建議）
- **以人頭/人形為準**：同一個人只算 1。
- 若人位於 ROI 邊界：建議採用一致規則，例如「中心點在 ROI 內才算」。
- 若遮擋嚴重：在 `notes` 註記（評估時可作為誤差解釋）。

## 4) 抽幀（給標註）
使用：
```bash
python scripts/04_sample_annotation_frames.py --config configs/oceanpark_cam1.yaml --every-seconds 10 --max-frames 200
```

你也可以透過 `--start-seconds` / `--end-seconds` 控制區間。

## 5) 標註工具
本流程工具無關：你可以用任何方式打開圖片並在 CSV 填數字：
- Excel/Google Sheets
- VS Code（CSV editor）
- 任何影像檢視器

> 如果你想更快：建議先用 `scripts/03_preview_overlay.py` 產生 preview 影片，確認 ROI/線位置正確，再開始人工計數。
