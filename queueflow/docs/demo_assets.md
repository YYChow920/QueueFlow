# Public Demo Assets (License-safe)

QueueFlow 的目標是支援使用者自己的 handheld clip（例如 mobile_cam1.mp4）。
但為了讓任何人能在 **不提供私人影片** 的前提下，仍可重現一次端到端 demo（QC → overlay → run_all → report），本專案提供「公開授權 demo clip」的下載流程。

## 原則

- **不把影片 commit 進 repo**：所有 demo 影片都在本機端按需下載到 `data/raw_videos/`。
- **可攜、可重現**：下載腳本只使用相對路徑，並寫出 `data/raw_videos/demo_manifest.json` 記錄來源與授權。
- **授權安全**：只使用 Wikimedia Commons 上授權清楚、連結穩定的檔案。

## Demo clips

### 1) `voa_queue`（Public Domain, VOA/USGov）

- URL（Wikimedia Commons 直連檔）：
  - https://upload.wikimedia.org/wikipedia/commons/1/14/Venezuelans_queuing_at_banks_in_Caracas.webm
- License basis（摘要）：
  - 由 VOA/USGov 來源而屬 Public Domain（以 Commons 檔案頁面標示為準）
- 用途：
  - 具有明顯排隊/人流場景，適合做 QueueFlow demo。
  - 也是 QueueFlow 的 **預設 Ultralytics Solutions demo clip**（見 `configs/demo_voa_queue_solutions.yaml`）。

### 2) `flying_tiger`（CC BY 3.0）

- URL（Wikimedia Commons 直連檔）：
  - https://upload.wikimedia.org/wikipedia/commons/4/48/Jubileum_Flying_Tiger_zorgt_voor_enorme_drukte_Burchtstraat.webm
- License basis（摘要）：
  - CC BY 3.0（以 Commons 檔案頁面標示為準；使用者需依要求標註作者/來源）
- 用途：
  - 可當作短片 smoke demo。

## 重要提醒：WebM 解碼

QueueFlow 依賴 OpenCV 讀取影片。
某些環境的 OpenCV build **可能無法解碼 WebM**。

- 若你下載成功但 QC/preview 無法開檔，請參考：
  - 安裝 `ffmpeg`（讓 OpenCV/系統解碼支援更完整）
  - 或改用其他 demo clip（例如 `flying_tiger`），或 MP4 格式的公開影片（同樣需確保授權清楚）

下載腳本會在下載後嘗試做一次簡單的 OpenCV open check；若失敗會印出可行的下一步提示。
