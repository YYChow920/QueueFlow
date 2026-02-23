# MOT17 Assets (Labels-only, License-safe)

本專案的 P12.1 目標是提供一條 **不需要人工標註** 的可重現評估路線：使用 MOT17 的 labels-only（GT + det）檔案，計算 QueueFlow 風格的 occupancy / inflow / outflow，並和 ground truth 做誤差評估。

## 授權與限制

- Dataset: MOTChallenge MOT17
- License: **CC BY-NC-SA 3.0**
  - **BY**：必須標註來源/作者（以 MOTChallenge 官方頁面為準）
  - **NC**：不得用於商業用途
  - **SA**：衍生內容需採相同授權

## 原則

- **不把 dataset commit 進 repo**：只下載到本機 `data/raw_datasets/`。
- Downloader 只做下載、解壓、與最小完整性檢查（zip 可開、size > 1MB）。
- 若官方下載需要互動式同意/登入而導致 403/redirect，請依照下方「手動下載」流程，**不要繞過授權/同意流程**。

## 來源連結（官方）

- MOT17 labels-only：`MOT17Labels.zip`
  - MOTChallenge data page（請以官方頁面為準）：https://motchallenge.net/data/MOT17/
  - 典型直連（可能因站台設定而失效）：https://motchallenge.net/data/MOT17Labels.zip

- （可選）完整資料：`MOT17.zip`
  - 典型直連（可能因站台設定而失效）：https://motchallenge.net/data/MOT17.zip

## 手動下載（fallback）

若 `python scripts/13_download_mot17_labels.py` 因 403/redirect 失敗：

1) 打開 MOTChallenge MOT17 資料頁，依頁面指示下載 `MOT17Labels.zip`。
2) 將下載的 zip 放到：
   - `data/raw_datasets/mot17_labels/MOT17Labels.zip`
3) 重新執行：
   - `python scripts/13_download_mot17_labels.py --skip-download`

> 注意：這個 fallback 只是在你已經完成官方授權/同意流程後，讓 QueueFlow 可以在本機做解壓與後續評估。
