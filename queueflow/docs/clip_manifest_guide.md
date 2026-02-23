# Clip Manifest Guide (Handheld)

目的：用一張可重現、thesis-friendly 的表格，記錄每支 handheld clip 的拍攝條件，讓後續的校準、QC、gate 結果更可辯護。

建議流程：
1. 將原始 clip 放到 `data/raw_videos/`
2. 先跑 QC：`python scripts/03_inspect_video_qc.py --config <your_config.yaml>`
3. 把 QC 輸出的 `duration_s` 等資訊填回 manifest
4. 在同一支 clip 上做 ROI/lines 校準、跑 pipeline、再做 gate

## 欄位說明

- `clip_id`：你自訂的唯一 ID（建議包含 camera/日期/序號）
- `filename`：相對路徑（建議以 repo root 為準，例如 `data/raw_videos/mobile_cam1.mp4`）
- `capture_date`：YYYY-MM-DD
- `start_time`：HH:MM（可選；若不知道可留空）
- `duration_s`：秒數（建議來自 QC JSON）
- `location_note`：地點與站位簡述（例如距離隊伍多遠、視角高低）
- `weekday_or_weekend`：`weekday` 或 `weekend`
- `holiday_flag`：`true/false`（或留空）
- `weather_note`：天氣簡述（例如 sunny/overcast/rainy）
- `camera_notes (shake/pan)`：是否抖動、是否 pan/tilt/zoom
- `remarks`：任何你希望之後回溯的補充（例如人潮高峰/臨時封路）

## 建議填寫原則
- 盡量使用「可驗證」的描述（例如時間、距離、是否 zoom），避免含糊詞。
- 若 clip 太短（<120s）或很抖，務必在 `camera_notes`/`remarks` 註記，讓後續 gate 解讀更一致。
