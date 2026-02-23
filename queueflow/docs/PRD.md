# QueueFlow PRD (摘錄)

目標：輸入排隊區域影片，輸出每個窗口的隊列指標 CSV；後續擴充到預測與介入建議。

## Phase 0：Bootstrap
- 專案結構、設定/日誌系統、最小測試

## Phase 1：Vision MVP
- YOLO 人員偵測 + 追蹤
- ROI occupancy、入口/出口線穿越計數
- 速度與停滯指標
- 以固定時間窗輸出 metrics CSV

更多細節請以本 repo 的 `docs/log_sheet.csv` 追蹤實作進度與產出。

---

## PRD 附錄／變更記錄（Addendum / Changelog）

**版本：2026-01-26（本次補充）**

### Scope Extension（超出 Phase 1 的擴充範圍）

本 repo 後續在使用者指示下，已延伸實作到以下任務（以 `docs/log_sheet.csv` 的 task_id 為準）：

- **P0.x（流程/可讀性/合規）**：P0.4、P0.5、P0.6
- **P2.x（視覺校驗工具）**：P2.1、P2.2
- **P3.x（Ground Truth + Vision 評估）**：P3.1、P3.2、P3.3
- **P4.x（Forecasting baselines + 回測）**：P4.1、P4.2、P4.3
- **P5.x（ML forecasting，小資料）**：P5.1、P5.2、P5.3
- **P6.x（介入建議規則）**：P6.1、P6.2、P6.3
- **P7.x（端到端報告/一鍵流程）**：P7.1

> 註：原始 action_plan / PRD 主體是「Vision → Forecast → Recommend」的整體規劃；此檔案（docs/PRD.md）是 repo 內的精簡摘錄，因此需要在此明確補上已完成 scope。

### 流程合規重設（Process Compliance Reset）

由 **2026-01-26 之後的 session 起**，嚴格遵守 log sheet governance：

1. **動手改任何 code／文件前**：必須先在 `docs/log_sheet.csv` 將該任務列設為 `IN_PROGRESS`，並填好 `planned_steps`。
2. **完成後**：必須更新成 `DONE`，並補齊 `artefacts`、`tests_run`、`issues_risks`、`next_actions`。
3. **若阻塞**：設為 `BLOCKED`，並在 `next_actions` 提供至少 2 個替代方案。
4. **本次起不再接受 retroactive logging**（不再事後補登）。

---

## Detector Fine-tuning Strategy & KPI Gate（Thesis-ready）

本專案的 2 小時預測路線（action_plan_v2）以 **rate-estimation + projection** 為主，避免依賴大量時間序列資料。
若必須選擇一個地方做訓練／微調，優先順序是：**person detector（YOLO）**。

理由：偵測漏人/誤檢會直接影響 ROI occupancy、inflow/outflow、stagnation 等所有下游指標；相較之下 tracking 多半可透過參數調整與規則改進。

### KPI Gate（採用新 weights 的量化門檻）

用同一段真實影片、同一份人工標註（ROI occupancy ground truth）比較不同 detector weights 的：

- ROI occupancy MAE
- ROI occupancy MAPE（排除 gt=0）

**Gate 建議（可在 thesis 中明確寫死）：**
- 相對 baseline，MAE 或 MAPE 至少改善 10%（或依你實際結果調整）

對比結果產出為 `data/processed/eval/detector_gate_comparison.json` 與 `.csv`。

### 授權與資料治理

- CrowdHuman 等公開資料集可能有非商業/不可散佈影像的限制。
- 本 repo 不包含任何第三方 dataset images；僅提供轉換/訓練/評估的可重現流程與腳本。
