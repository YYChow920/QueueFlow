# Mobile ROI/Line Calibration Guide (Handheld Clips)

本文件的目標：讓你在拿到一支 2–5 分鐘 handheld clip 時，可以**快速且一致地**完成 ROI/entry/exit lines 校準，並降低 direction gating 與停滯指標的常見錯誤。

> 建議搭配：`configs/mobile_cam1.yaml`、`scripts/02_export_first_frame.py`、`scripts/03_preview_overlay.py`

## 0) 建議工作流程（最短路徑）

1. `python scripts/00_sanity_check_inputs.py --config configs/mobile_cam1.yaml`
2. `python scripts/02_export_first_frame.py --config configs/mobile_cam1.yaml`
3. 打開 `output_dir/first_frame.jpg`，在圖上挑 ROI/line 點位（像素座標）
4. 回填 YAML：`roi_polygon` / `entry_line` / `exit_line`
5. `python scripts/03_preview_overlay.py --config configs/mobile_cam1.yaml --max-seconds 10`
6. 反覆調整直到 overlay 合理（再進入 end-to-end：`python scripts/run_all.py ...`）

## 1) ROI polygon 怎麼選（roi_polygon）

目標：ROI 應該只覆蓋「你要計數的人群區域」，避免把背景路人/無關區域算進來。

建議：
- 先用 4–6 個點畫一個「保守」ROI（寧可小一點）
- ROI 的邊界要避開：
  - 會大量穿過但不屬於隊伍的區域（旁邊走道）
  - 反光玻璃/海報等容易誤檢的區域
- ROI 要盡量貼近地面區域（人腳/身體常出現的地方），避免把天空/天花板納入

檢查：
- 在 overlay preview 中，看 ROI 是否穩定包住隊列（不會因手抖而大幅錯位）

## 2) entry/exit lines 怎麼放（entry_line / exit_line）

目標：用兩條線近似「進入隊列」與「離開隊列」的事件。

建議：
- 線要**橫跨主要通行路徑**（人會穿越它，而不是沿著它走）
- entry/exit 線盡量不要太靠近畫面邊緣（手持晃動容易讓線失效）
- entry/exit 線最好彼此分離，避免同一位置同時被當作 entry+exit

常見放錯：
- 線放在 ROI 內部：會把 ROI 內部走動誤當成 inflow/outflow
- 線放在 ROI 外太遠：人進出 ROI 的事件會漏掉

## 3) 用 overlay 驗證 direction gating（entry_direction / exit_direction）

QueueFlow 支援 direction gating：`ANY | POS_TO_NEG | NEG_TO_POS`。

建議做法：
1. 先用 `ANY` 跑 overlay，確認 line crossing 的位置正確。
2. 如果 inflow/outflow 大量反向，才開始調 direction。

如何判斷方向：
- 先選 1–2 個明顯的「進入隊伍」行走路徑，觀察 overlay：
  - 若進入隊伍的人被計到 outflow，表示 entry/exit 線或 direction 可能反了
- 若難以直覺判斷：
  - 先只用 `ANY`，等拿到更多 ground truth（P10.3）再鎖 direction

## 4) 停滯（stagnation_ratio / stagnation_speed_threshold_px_s）調參

目前 `stagnation_ratio` 的定義：在一段時間內，追蹤到的目標中「速度小於門檻」的比例。

### 推薦起始值
- `stagnation_speed_threshold_px_s`: 10（預設）

### 調整原則
- 若 overlay 顯示多數人明顯在走，但 stagnation_ratio 很高：把門檻**調低**（例如 6–8）
- 若人幾乎不動，但 stagnation_ratio 很低：把門檻**調高**（例如 12–18）

注意：像素/秒會受到 `resize_width`、相機距離與手持抖動影響，所以這個門檻**必須每個場景校準**。

## 5) 常見失敗模式（handheld 特別容易踩）

- 大幅 pan/tilt：ROI/lines 在畫面上的相對位置改變，導致 occupancy/inflow/outflow 失真
- 劇烈晃動：tracking 不穩，速度估計變大，stagnation_ratio 失真
- 人只露出半身/快速進出邊界：detector/tracker 容易斷軌，line crossing 事件不穩
- 遮擋嚴重（密集隊伍）：detector 漏檢，ROI occupancy 低估（這也是 fine-tune 的核心動機）

對策（不新增功能前提）：
- 盡量固定站位與角度
- 先把 `resize_width` 固定（例如 960），避免不同解析度造成閾值不可比
- 先用 `ANY` direction，等有 ground truth 再鎖 gating

