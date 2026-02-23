# QueueFlow

QueueFlow 會將「排隊區域」影片（如海洋公園售票入口）轉成每個時間窗的隊列指標 CSV：
- `occupancy`：ROI 內的人數（以追蹤 ID 計）
- `inflow/outflow`：穿越入口/出口計數線的人流
- `avg_speed`：活躍追蹤目標平均速度（像素/秒）
- `stagnation_ratio`：低速（停滯）目標比例

目前已涵蓋 Vision MVP（Phase 0/1）、基線預測（Phase 4）、規則式建議（Phase 6）與簡易報告/一鍵流程（Phase 7）。

## 1) 環境需求
- Python 3.10+（建議 3.11）
- macOS / Linux / Windows 皆可

安裝：
```bash
cd queueflow
python -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
```

> 依照你機器環境，`ultralytics` 會安裝 PyTorch（可能較大）。若你只想先跑 unit tests，不需要影片/模型也能跑。

### Local UI requirements（Streamlit）
The local guided runner (`scripts/33_local_ui.py`) requires **Streamlit ≥ 1.37** for the best experience.

| Feature | Min version | Degraded behaviour on older Streamlit |
|---|---|---|
| `st.fragment` (download buttons) | 1.37 | Download clicks trigger a full page rerun |
| `st.status` (pipeline progress) | 1.29 | Falls back to `st.spinner` (no step labels) |

If you are running an older Streamlit, the UI will display a warning banner at the top of the page and continue to work with reduced UX.

## 2) 資料放置
- 將原始影片放到：`queueflow/data/raw_videos/`
- 例如：`queueflow/data/raw_videos/oceanpark_cam1.mp4`

## 3) 設定檔（ROI / lines）
編輯：`queueflow/configs/oceanpark_cam1.yaml`

### 如何量 ROI/線座標？
建議做法：
1. 從影片擷取一張代表性的畫面
2. 用任何影像標註工具（例如 Preview / Photoshop / labelme / cv2 的簡單點選工具）量測像素座標
3. 把座標填進 YAML

快速擷取幀：
```bash
python scripts/01_extract_frames.py --config configs/oceanpark_cam1.yaml --num-frames 1
```

## 4) 執行 Vision Pipeline
```bash
python scripts/02_run_vision_pipeline.py --config configs/oceanpark_cam1.yaml
```

> 第一次執行時 `ultralytics` 可能會：
> - 自動下載 `yolov8n.pt` 權重
> - 在你的家目錄建立 Ultralytics settings
> 這些屬正常現象。

## 4.1) 產生校準用預覽影片（Overlay）
當你要調 ROI/entry/exit 線位置與方向時，先輸出一段帶 overlay 的短片最有效：
```bash
python scripts/03_preview_overlay.py --config configs/oceanpark_cam1.yaml --max-seconds 10
```

輸出：`data/processed/preview_<video_id>.mp4`

## Mobile Clip Setup（Handheld 2–5 分鐘）

QueueFlow 的 thesis-ready 重點路線是「handheld 短片 + 低資料 projection」，因此建議用手機在現場拍攝 2–5 分鐘 eye-level clip。

### 拍攝建議（讓 ROI/lines 好校準）
- 盡量固定站位與角度（避免劇烈晃動與 zoom）
- 讓排隊區域完整入鏡，入口/出口方向清楚
- 解析度建議 720p/1080p；若太大可用 `resize_width` 降到 ~960

### 建立 mobile config
- 參考：`configs/mobile_cam1.yaml`（可選：`configs/mobile_cam2.yaml`）
- 先用 sample video 跑通流程，再把 `input_video_path` 改成你的真實 handheld clip（放在 `data/raw_videos/`）
- `detector_weights_path` 可指定你的 fine-tuned `best.pt`（預設 `yolov8n.pt`）

### Clip manifest（拍攝條件紀錄）
建議為每支 handheld clip 填一列 manifest，讓後續校準/QC/gate 結果可回溯：
- Template: `docs/clip_manifest_template.csv`
- Guide: `docs/clip_manifest_guide.md`

### Privacy / Ethics
- 建議先讀：`docs/privacy_ethics.md`
- Config 安全預設值：
	- `save_raw_frames: false`（避免預設輸出影格圖片）
	- `save_preview_video: true`（ROI/lines sanity check 用；敏感場域可設 `false`）

### ROI/Lines 校準 checklist（用 overlay 快速迭代）
0. 先跑輸入 sanity check（確保路徑/基本欄位沒問題）：
	```bash
	python scripts/00_sanity_check_inputs.py --config configs/mobile_cam1.yaml
	```

1. 跑 handheld QC（不會擋流程，只會給警告與建議設定）：
	```bash
	python scripts/03_inspect_video_qc.py --config configs/mobile_cam1.yaml
	```
	- 若 `too_short=true`（<120s）：建議把 `forecast_bin_seconds` 調到 30–60，讓 bins 夠多
	- 若 `very_short=true`（<40s）：建議先 nowcast-only + projection scenarios（避免做數值 backtest）
	- 若 `shaky=true`：手持晃動會讓 tracking/速度/停滯指標更噪，優先改善拍攝穩定性

2. 匯出首幀（用來挑 ROI/lines 像素座標）：
	```bash
	python scripts/02_export_first_frame.py --config configs/mobile_cam1.yaml
	```
	- 產出：`<output_dir>/first_frame.jpg`
	- 詳細指南：`docs/mobile_calibration_guide.md`

3. 跑 10 秒 preview：
	```bash
	python scripts/03_preview_overlay.py --config configs/mobile_cam1.yaml --max-seconds 10
	```
	- 若 config 設了 `save_preview_video: false`，此步會被停用；可加 `--force` 覆蓋。

### Batch runs（多支 clips 一次跑完）
用 batch manifest 把多支 config 一次跑完，並輸出 summary + demo index：
- Template: `docs/batch_run_manifest_template.csv`

```bash
python scripts/23_batch_run_manifest.py --manifest docs/batch_run_manifest_template.csv --continue-on-error
python scripts/24_build_demo_index.py --summary-csv data/processed/batch_runs/<batch_id>/batch_summary.csv --clip-manifest docs/clip_manifest.csv
```

### Latency profiling（可寫入 report）
```bash
python scripts/25_profile_latency.py --config configs/mobile_cam1.yaml --max-seconds 10
python scripts/08_report.py --config configs/mobile_cam1.yaml
```

## Real Handheld Pack（Private, non-committed）

原則（務必先讀）：`docs/handheld_data_handling.md`

### Step A — 放入 clips（私有，不提交）
把你的 4 支 handheld clips 放到：
- `data/raw_videos/oceanpark_real/`

（這個資料夾與生成物已被 `.gitignore` 忽略，避免誤提交。）

### Step B — 一鍵初始化 pack（生成 configs + 私有 manifest）
```bash
python scripts/26_init_handheld_pack.py --input_dir data/raw_videos/oceanpark_real/ --pack_id <pack_id> --mode both
```

會生成（皆為 private/local，已 gitignore）：
- `configs/handheld_real/<pack_id>/*.yaml`
- `docs/handheld_manifest_<pack_id>.csv`

### Step C — 每支 clip 校準 ROI/lines（必要）
對每個生成的 config：
```bash
python scripts/00_sanity_check_inputs.py --config <cfg>
python scripts/03_inspect_video_qc.py --config <cfg>
python scripts/02_export_first_frame.py --config <cfg>
python scripts/03_preview_overlay.py --config <cfg> --max-seconds 10
```
再依 preview 調整 `roi_polygon` / `entry_line` / `exit_line`。

### Step D — Batch run（standard / solutions / both）
```bash
python scripts/23_batch_run_manifest.py --manifest docs/handheld_manifest_<pack_id>.csv --continue-on-error
```

Batch runner 的 QC gate：
- 若 `too_short=true` → 會標記 `status=SKIPPED_TOO_SHORT` 並跳過該 clip。
- 若 `shaky=true` → 仍會跑，但會在 summary 裡標記 `warnings=QC_SHAKY`。

### Step E — 產生 consolidated index
```bash
python scripts/24_build_demo_index.py --summary-csv <batch_dir>/batch_summary.csv
```

4. 打開輸出的 preview（在 `output_dir` 底下的 `preview_<video_id>.mp4`），確認：
	- ROI polygon 是否剛好包住「你要計數的排隊區域」
	- entry/exit line 是否橫跨主要進出路徑
	- `entry_direction` / `exit_direction` 是否合理（不確定就先用 `ANY`）

5. 反覆調 `roi_polygon` / `entry_line` / `exit_line` 直到 overlay 視覺上合理

### When you add real clip（解除 P10.2 BLOCKED 後要跑的順序）
當你把真實 2–5 分鐘 handheld clip 放到 `data/raw_videos/`（例如 `mobile_cam1.mp4`）並更新 `configs/mobile_cam1.yaml` 的 `input_video_path` 後，依序跑：

```bash
python scripts/00_sanity_check_inputs.py --config configs/mobile_cam1.yaml
python scripts/03_inspect_video_qc.py --config configs/mobile_cam1.yaml
python scripts/02_export_first_frame.py --config configs/mobile_cam1.yaml
python scripts/03_preview_overlay.py --config configs/mobile_cam1.yaml --max-seconds 10
python scripts/run_all.py --config configs/mobile_cam1.yaml
```

> `run_all.py` 會產出 report；若 `output_dir/qc/video_qc_<video_id>*.json` 存在，report 會自動加入 QC 摘要（可先跑 `python scripts/03_inspect_video_qc.py --config configs/mobile_cam1.yaml` 產生）。

## Repo Leak Guardrails（防誤提交私有檔案）

`.gitignore` 只會忽略「未被 git 追蹤」的檔案；若某些私有 clips / manifests / configs 已經被追蹤或被 `git add` stage，仍然可能被 commit。

QueueFlow 提供一個輕量 guard 來阻擋這類誤提交：

### 1) Repo guard 腳本
（在 `queueflow/` 目錄下執行）

```bash
python3 scripts/27_repo_guard.py --mode tracked
python3 scripts/27_repo_guard.py --mode staged
python3 scripts/27_repo_guard.py --mode both
```

若被擋下（例如 `docs/handheld_manifest_*.csv` 或 `configs/handheld_real/**` 已被追蹤/暫存），請依錯誤訊息使用：
- `git rm --cached <path>`（取消追蹤、保留本機檔案）

### 2) 啟用 pre-commit hook（無外部依賴）
（在 git repo 根目錄：含 `queueflow/` 的那層目錄）

```bash
git config core.hooksPath .githooks
chmod +x .githooks/pre-commit
```

啟用後，每次 commit 前會自動執行 staged-path guard（等同 `--mode staged`）。

### 3) Optional: secret scanning（非強制，防禦加強）

#### Option A — git-secrets（可選）
- 安裝後依你團隊規範註冊 patterns，並在本機做稽核：
	- `git secrets --scan`（掃工作目錄）
	- `git secrets --scan-history`（稽核歷史；可能較久）

#### Option B — gitleaks（可選）
- 可在本機安裝後手動跑：`gitleaks detect --redact`
- 也可把它接到你自己的 pre-commit / CI，但本 repo 不強制要求（避免增加安裝負擔）。

## CI Guardrails（PR/Push 自動防護）

本 repo 在 GitHub Actions 會自動執行：
- `python scripts/27_repo_guard.py --mode tracked`

目的：在 PR / push 時阻擋任何「已被追蹤」的私有 handheld pack 檔案（例如 manifests / configs / raw clips）混入版本庫。

另外也提供 CI-only 的 gitleaks secret scanning（defence-in-depth）：
- 預設啟用；如需停用，可在 repo variables 設定 `ENABLE_GITLEAKS=false`，或用 workflow_dispatch 的 input 關掉。

## CI Thesis Results Pack（Artifacts）

本 repo 提供一個手動觸發（`workflow_dispatch`）的 GitHub Actions workflow 來建立並上傳 thesis results pack（只包含衍生輸出）：
- Workflow: `.github/workflows/thesis_results.yml`
- Artifact path: `queueflow/data/processed/thesis_results/**`

執行方式：
1) 到 GitHub → Actions → "Thesis Results Pack"
2) 點 "Run workflow"（手動觸發）
3) 等 workflow 跑完後，在該次 run 的 Artifacts 區塊下載 `thesis-results-pack`

注意：
- Workflow 會使用 public demo clip（`voa_queue`）產出最小可用 artefacts；**不會**上傳 raw videos 或 private manifests。
- Artifact retention 是有限期（workflow 目前設 `retention-days: 14`；實際上限仍受 repo/org 設定限制）。

## CI Appendix Pack（Artifacts）

本 repo 提供一個手動觸發（`workflow_dispatch`）的 GitHub Actions workflow 來建立並上傳 appendix pack（只包含衍生輸出）：
- Workflow: `.github/workflows/appendix_pack.yml`
- Artifact name: `thesis-appendix-pack`
- Artifact path: `queueflow/data/processed/thesis_appendix_pack/**`

執行方式：
1) 到 GitHub → Actions → "Appendix Pack"
2) 點 "Run workflow"（可選是否要 build DOCX；PDF 預設關閉）
3) 等 workflow 跑完後，在該次 run 的 Artifacts 區塊下載 `thesis-appendix-pack`

注意：
- Workflow 會使用 public demo clip（`voa_queue`）建立最小可用結果；**不會**上傳 raw videos 或 private manifests。
- Artifact retention 是有限期（workflow 設 `retention-days: 14`；實際上限仍受 repo/org 設定限制）。
- PDF 需要 LaTeX engine（例如 `xelatex`）；workflow 會 best-effort 安裝並在缺少時跳過 PDF（base pack 仍會成功）。

## Permanent download（GitHub Release）

Artifacts 有 retention 期限；如果你需要「長期穩定的下載連結」（GitHub release assets 的 `browser_download_url`），可以用本 repo 的手動 workflow 建立一個 **Draft Release** 並上傳固定檔名的資產。

- Workflow: `.github/workflows/release_assets.yml`
- 需要權限：`contents: write`（workflow 已設定）
- 會上傳的資產（固定檔名）：
	- `appendix_pack.zip`
	- `thesis_results.zip`
	- （可選）`evaluation.docx`
	- （可選）`evaluation.pdf`

執行方式：
1) GitHub → Actions → "Release Assets" → Run workflow
2) `tag` 可用預設 `auto`（會自動產生 `appendix-YYYYMMDD-HHMM`）或自行填入（例如 `v2026.02.11`）
3) 預設會建立 `draft=true` 的 release，方便你先人工檢查 assets 再發布

注意：
- Release 只會包含 **public demo 的衍生輸出**（results/figures/tables/write-up/appendix）。請勿把 raw videos 或 private manifests 放進 `data/processed/` 的可發佈資料夾。
- 若遇到 permission error（例如在 fork 或權限受限 repo），可改用 fine-scoped PAT：把 token 存成 repo secret（例如 `RELEASE_TOKEN`），並在 workflow 裡把 `GH_TOKEN` 改指向該 secret。

## Publish Demo Site（GitHub Pages）

這會發布一個很小的靜態站點（HTML entry + Markdown 來源），內容只包含**衍生輸出**：
- 最新 thesis results pack：`data/processed/thesis_results/*/results_pack.md`（以及 `figures/`、`tables/`）
- （可選）最新 demo index：`data/processed/batch_runs/**/demo_index.md`

### Local build

1) 先產生 results pack：
```bash
python scripts/28_build_thesis_results_pack.py
```

2) 產生站點到 `docs/site/`：
```bash
python scripts/29_build_pages_site.py
```

輸出入口頁：`docs/site/index.html`（適合 GitHub Pages 直接展示）。

### CI deploy

1) GitHub Pages 設定（一次性）：
- Repo → Settings → Pages → Source → 選 `GitHub Actions`

2) 手動觸發部署：
- GitHub → Actions → `pages_demo` → Run workflow

Workflow 會在 CI 重新跑最小 demo、產生 results pack，再部署 `queueflow/docs/site/`。

## 5) 跑測試
```bash
python -m pytest -q
```

## Thesis Results Pack（Figures + Tables；thesis-ready）

這個工具會從**既有的衍生 artefacts**（batch summary、metrics CSV、latency profile、MOT17 eval summaries、forecast eval details）自動整理出 thesis-ready 的：
- Figures：`PDF`（vector）+ `PNG`（dpi=300）
- Tables：`CSV` + `Markdown` + `LaTeX`
- 一個 `results_pack.md` index 方便引用

注意：它**不會讀取/複製原始影片或 private manifests**，只會讀取 pipeline 已輸出的 metrics / reports / JSON summaries。

### 快速用法

1) 先跑一個最小 batch（確保有 `batch_summary.csv`）：
```bash
python scripts/23_batch_run_manifest.py --manifest docs/batch_run_manifest_template.csv --continue-on-error --max-clips 1
```

2) 產生 results pack：
```bash
python scripts/28_build_thesis_results_pack.py
```

輸出預設會寫到：
- `data/processed/thesis_results/<timestamp>/`

### 常用參數
- 指定 batch summary：
```bash
python scripts/28_build_thesis_results_pack.py --batch_summary_csv data/processed/batch_runs/<batch_id>/batch_summary.csv
```

- 指定輸出資料夾：
```bash
python scripts/28_build_thesis_results_pack.py --out_dir data/processed/thesis_results/my_run
```

### Dependencies
- 需要 `matplotlib`。
- `pandas` / `tabulate` **非必需**：若沒裝，Markdown/LaTeX tables 會用內建 fallback writer（格式較簡單，但可直接用於論文附錄）。

## Generate Thesis Evaluation Snippets（Captions + Notes）

從最新的 thesis results pack（`data/processed/thesis_results/*/`）自動生成 thesis-ready 的文字片段（British English），輸出到 `docs/thesis/`：
- `evaluation.md`（narrative）
- `figure_captions.md`（Fig. 1..N captions）
- `figure_descriptions.md`（accessibility descriptions）
- `table_notes.md`（table notes）
- `evaluation.tex_snippet`（可選：LaTeX snippet）

```bash
python scripts/30_generate_evaluation_writeup.py
```

指定 results pack 資料夾（例如想固定引用某次跑出的 `<timestamp>`）：
```bash
python scripts/30_generate_evaluation_writeup.py --results_dir data/processed/thesis_results/<timestamp>
```

## Build Appendix Pack（folder + ZIP；optional DOCX/PDF）

把 thesis write-up（`docs/thesis/*.md`）與最新 thesis results pack 的 `figures/`、`tables/` 打包成一個可分享的 appendix folder，並額外輸出同名 `.zip`。

最保險（不需要 Pandoc / LaTeX）：
```bash
python scripts/30_generate_evaluation_writeup.py
python scripts/31_build_appendix_pack.py --docx=off --pdf=off
```

自動偵測（若有安裝 `pandoc` 才會輸出 DOCX/PDF；缺少時會跳過但不失敗）：
```bash
python scripts/31_build_appendix_pack.py
```

說明文件（pack 內容與選項）：
- `docs/thesis/appendix_pack.md`

## MOT17 Labels-Only Evaluation（不需要人工標註）

這條路線用 MOT17 的 labels-only（GT + det，無需影像）建立一個可重現的評估流程：
- `occupancy`：每個 frame 內 ROI 人數（由 GT / tracker IDs）
- `inflow/outflow`：用 track centroid 穿越一條合成的 entry line（預設為畫面垂直中線）計算

授權/來源說明請先看 [docs/mot17_assets.md](docs/mot17_assets.md)（CC BY-NC-SA 3.0；dataset 不可進 repo）。

```bash
python scripts/13_download_mot17_labels.py
python scripts/17_eval_mot17_labels.py --sequence MOT17-02-SDP
python -m pytest -q
```

### MOT17 Appendix in Report（把評估結果自動附在 report 後面）

`scripts/08_report.py` 會自動尋找最新的 MOT17 labels-only 評估輸出（`data/processed/mot17_eval/**/eval_summary_*.json`），並把摘要附在 report 的 Appendix。

```bash
python3 scripts/13_download_mot17_labels.py
python3 scripts/17_eval_mot17_labels.py --sequence MOT17-02-SDP
python3 scripts/08_report.py --config configs/demo_voa_queue_solutions.yaml
```

提醒：MOTChallenge datasets 為 CC BY-NC-SA 3.0（需署名、非商用、相同方式分享），且 dataset 檔案不可 commit 進 repo。詳見 [docs/mot17_assets.md](docs/mot17_assets.md)。

## MOT17 Full Images Evaluation（YOLO 偵測 + 追蹤；不需要人工標註）

這條路線會下載 MOT17 full images（含 `img1/`），用 Ultralytics YOLO + tracker（BoT-SORT/ByteTrack）在影像上跑出 track IDs，並：
- 匯出 MOTChallenge 10 欄格式的預測檔（供 TrackEval / 後續工具使用）
- 以 QueueFlow 的預設幾何（full-frame ROI + 垂直中線）計算 occupancy / inflow / outflow，對齊 GT 做 MAE/MAPE

授權/來源說明請先看 [docs/mot17_assets.md](docs/mot17_assets.md)（CC BY-NC-SA 3.0；dataset 不可進 repo）。

```bash
python scripts/19_download_mot17_full.py --sequence MOT17-02-SDP
python scripts/20_run_ultralytics_on_mot17.py --sequence MOT17-02-SDP --max-frames 200
python scripts/22_eval_mot17_full_queue_metrics.py --sequence MOT17-02-SDP --bin_seconds 10

# Optional: standard MOT metrics (HOTA/MOTA/IDF1) via TrackEval
python scripts/21_trackeval_mot17.py --sequence MOT17-02-SDP

# Appendix sections will appear even if eval files are missing (resilient)
python scripts/08_report.py --config configs/demo_voa_queue_solutions.yaml

python -m pytest -q
```

## 6) Phase 3：抽幀與人工標註（Occupancy Ground Truth）
在沒有 GPU 的情況下，最有效的提升方式通常是先建立少量 ground truth 做評估，並為後續（可選）微調做準備。

手動標註（填 `roi_occupancy_manual`）的具體規則與快速操作，請看 [docs/manual_labelling_guide.md](docs/manual_labelling_guide.md)（可先用 `python scripts/12_open_annotation_folder.py --config configs/mobile_cam1.yaml` 印出 frames/CSV 路徑）。

抽幀產生標註清單：
```bash
python scripts/04_sample_annotation_frames.py --config configs/oceanpark_cam1.yaml --every-seconds 10 --max-frames 200
```

```bash
python scripts/06_run_forecast.py --config configs/oceanpark_cam1.yaml
```

輸出：
- `data/processed/binned_metrics_<video_id>.csv`
- `data/processed/forecast_<video_id>.csv`
- `data/processed/eval/forecast_eval_summary_<video_id>.json`
- `data/processed/eval/forecast_eval_details_<video_id>.csv`

提供一個不依賴 sklearn 的簡易 ML 版本（ridge regression + lag features）。當你的 binned 資料夠長時（至少 `lags+1` 個 bins），可以跑：

```bash
python scripts/09_run_forecast_ml.py --config configs/oceanpark_cam1.yaml --lags 6 --alpha 1.0
```

輸出：
- `data/processed/forecast_ml_<video_id>.csv`

Baseline vs ML 比較（同一套 walk-forward backtesting protocol）：

```bash
python scripts/10_compare_baseline_vs_ml.py --config configs/oceanpark_cam1.yaml --baseline exp_smoothing --lags 6 --alpha 1.0
```

輸出：
- `data/processed/eval/forecast_compare_<video_id>.json`

根據「目前 metrics」+「2 小時 forecast」產生干預建議：

```bash
python scripts/07_recommend.py --config configs/oceanpark_cam1.yaml
```

輸出：
- `data/processed/recommendations_<video_id>.json`
- `data/processed/recommendations_<video_id>.csv`


## Phase 7 — End-to-end Runbook（portable commands）

這一段把 end-to-end 流程整理成「照順序跑就會產出 metrics/forecast/recs/report」的 runbook。

### Public Demo（不需要你的私人 clip）

如果你還沒有自己的 handheld clip（所以 P10.2 仍是 BLOCKED），可以先用公開授權的 demo 影片跑一次完整流程。
QueueFlow **不會**把影片 commit 進 repo；會按需下載到 `data/raw_videos/`。授權/來源說明請看 [docs/demo_assets.md](docs/demo_assets.md)。

```bash
python scripts/11_download_demo_clips.py --video_id voa_queue
python scripts/00_sanity_check_inputs.py --config configs/demo_voa_queue.yaml
python scripts/03_inspect_video_qc.py --config configs/demo_voa_queue.yaml
python scripts/03_preview_overlay.py --config configs/demo_voa_queue.yaml --max-seconds 10
python scripts/run_all.py --config configs/demo_voa_queue.yaml
```

> Note：此 demo 是為了重現 end-to-end 流程；不等同於你的真實 handheld 評估與驗收（P10.2）。

#### Solutions Demo（Ultralytics Solutions counting 路線）

這個路線會用 Ultralytics Solutions（RegionCounter + ObjectCounter）產出 `metrics_solutions_<video_id>.csv`，並讓 report 顯示 `metrics_source=solutions`（代表 metrics 來源不是 QueueFlow 原本的 vision pipeline）。

輸出會寫到 `configs/demo_voa_queue_solutions.yaml` 指定的 `output_dir`（預設：`data/processed/demo_voa_queue_solutions/`）。

```bash
python scripts/11_download_demo_clips.py --video_id voa_queue
python scripts/00_sanity_check_inputs.py --config configs/demo_voa_queue_solutions.yaml
python scripts/03_inspect_video_qc.py --config configs/demo_voa_queue_solutions.yaml
python scripts/03_preview_overlay.py --config configs/demo_voa_queue_solutions.yaml --max-seconds 10
python scripts/16_run_all_solutions.py --config configs/demo_voa_queue_solutions.yaml --max-seconds 10
python -m pytest -q
```

### Runbook（依序執行）

以下以 `configs/mobile_cam1.yaml` 為例（你也可以換成其他 config）。

> Note：以下指令預設用 `python`；若你的系統沒有 `python`（或 `python --version` 顯示 2.x），請改用 `python3`。

（Optional）快速確認：
```bash
python --version
python3 --version
```

#### 先改 config：Sample smoke vs Real handheld

這裡只列「新手照抄必改」的欄位；ROI/lines 的細節與校準流程請看 [docs/mobile_calibration_guide.md](docs/mobile_calibration_guide.md)。

##### A) Sample video smoke run（快速 sanity check）

目標：確認 pipeline 能跑通、產出檔案位置正確（不追求 ROI/lines 準確）。

- `input_video_path`: 指向 repo 內 sample，例如 `data/raw_videos/oceanpark_cam1.mp4`
- `output_dir`: 建議用不會覆蓋你正式結果的資料夾，例如 `data/processed/smoke_mobile_cam1`
- `detector_weights_path`: 保持預設 `yolov8n.pt`（或你已下載的權重檔）
- `forecast_bin_seconds`: 若 sample 很短（20–40s），建議先改小（例如 10–30）避免 bins 太少
- `roi_polygon` / `entry_line` / `exit_line` / `entry_direction` / `exit_direction`: 可先沿用範本（overlay 主要用來檢查畫面是否正常）

##### B) Real handheld clip run（建議 2–5 分鐘）

目標：用你自己的 handheld clip 做 ROI/lines 校準，讓 metrics / forecast / recommend 更有意義。

- `input_video_path`: 放入 `data/raw_videos/` 後填相對路徑，例如 `data/raw_videos/my_handheld_cam1.mp4`
- `output_dir`: 建議每次實驗用獨立資料夾，例如 `data/processed/mobile_cam1_2026-02-03/`
- `roi_polygon`: 用第 2 步輸出的 `first_frame.jpg` 選出 ROI 多邊形座標
- `entry_line` / `exit_line`: 在畫面上放兩條線，對應「進場/離場」的穿越
- `entry_direction` / `exit_direction`: 先用 `ANY` 跑通並用 overlay 確認方向，再收斂成 `POS_TO_NEG` 或 `NEG_TO_POS`
- `window_seconds`: 常用 1–3；clip 越晃/人越密，越需要用 overlay 觀察是否穩定
- `forecast_bin_seconds`: 常用 30–120；clip 太短就改小、clip 夠長可改大（例如 60）

##### Config Quick Reference

| Field | What it controls | Typical values | Common mistakes |
| --- | --- | --- | --- |
| `input_video_path` | 輸入影片路徑 | `data/raw_videos/oceanpark_cam1.mp4`（smoke） / `data/raw_videos/<your_clip>.mp4`（real） | 填成機器絕對路徑、或檔案不存在 |
| `output_dir` | 所有輸出根目錄 | `data/processed/smoke_mobile_cam1` / `data/processed/mobile_cam1_<run_id>` | 不小心覆蓋前次結果 |
| `roi_polygon` | 計算 occupancy 的 ROI 多邊形 | 4–8 個點（像素座標） | 點順序亂/跑到畫面外，導致 occupancy 異常 |
| `entry_line` / `exit_line` | inflow/outflow 計算的穿越線段 | 兩點定義一條線 | 線段放錯位置或太短，幾乎抓不到穿越 |
| `entry_direction` / `exit_direction` | 穿越方向 gating | `ANY`（先跑通）→ `POS_TO_NEG`/`NEG_TO_POS`（校準後） | 方向設錯造成 inflow/outflow 反了或接近 0 |
| `window_seconds` | metrics 視窗聚合粒度 | 1–3（mobile 常用 2） | 設太大導致反應太慢；設太小導致噪音太高 |
| `forecast_bin_seconds` | forecast/binning 粒度 | 10–30（短 clip）/ 30–120（2–5 分鐘 clip） | clip 太短但 bin 設太大，導致 bins 不足、eval 變空 |

1) Sanity check（路徑/必要欄位/輸出目錄）
```bash
python scripts/00_sanity_check_inputs.py --config configs/mobile_cam1.yaml
```

2) 匯出首幀（用來挑 ROI/lines 像素座標）
```bash
python scripts/02_export_first_frame.py --config configs/mobile_cam1.yaml
```

3) Handheld QC（產 QC JSON；report 會自動摘要）
```bash
python scripts/03_inspect_video_qc.py --config configs/mobile_cam1.yaml
```

4) Overlay preview（先用短片確認 ROI/lines/direction gating）
```bash
python scripts/03_preview_overlay.py --config configs/mobile_cam1.yaml --max-seconds 10
```

5) End-to-end（vision → metrics → forecast → recommend → report）
```bash
python scripts/run_all.py --config configs/mobile_cam1.yaml
```

### Ultralytics Solutions mode（RegionCounter / ObjectCounter）

QueueFlow 也提供一條「平行」的計數 backend：使用 Ultralytics 官方 Solutions
- ROI occupancy：`RegionCounter`
- 進出計數（in/out）：`ObjectCounter`（line region）

它**不會**改動既有 `run_all.py` 行為；你要手動執行 Solutions runner 才會產生 `metrics_solutions_*.csv` 與 `preview_solutions_*.mp4`。

執行（以 public demo config 為例）：
```bash
python scripts/15_run_solutions_count.py --config configs/demo_voa_queue.yaml --max-seconds 10
```

Notes:
- 需要 `ultralytics.solutions`（可用 `python -c "import ultralytics; from ultralytics import solutions; print(ultralytics.__version__)"` 快速檢查）。
- macOS + 新版 Python（例如 3.14）常見狀況：原生 `lap` C-extension 可能因缺少 Xcode Command Line Tools 而無法編譯。QueueFlow 內建 [src/lap.py](src/lap.py) 的純 Python shim（用 SciPy Hungarian solver）讓 tracking-based counters 仍可跑 demo，但速度會較慢。
- runner 會設定 `YOLO_AUTOINSTALL=false`，避免 Ultralytics 在缺依賴時嘗試呼叫系統 `pip` 自動安裝（常導致 `pip: command not found` 的噪音）。
- `ObjectCounter` 的 in/out 方向取決於 line 兩點順序；交換兩點會翻轉 in/out。
- Solutions 產出的 metrics 目前只包含 `occupancy/inflow/outflow`；`avg_speed/stagnation_ratio` 會填 0.0（避免影響既有 forecast/recommend 邏輯）。

### Outputs（都在 config 的 output_dir 底下）

以 `configs/mobile_cam1.yaml` 為例，`output_dir` 預設會是 `data/processed/mobile_cam1/`（以你的 config 為準）。常見輸出包含：
- `metrics_<video_id>.csv`
- `binned_metrics_<video_id>.csv`
- `forecast_<video_id>.csv`
- `recommendations_<video_id>.json` / `recommendations_<video_id>.csv`
- `report_<video_id>.md`
- `qc/video_qc_<video_id>.json`
- `preview_<video_id>.mp4`
- `first_frame.jpg`

> Note：只要 `output_dir/qc/video_qc_<video_id>*.json` 存在，report 會自動加入 QC summary。

### 如果你只有 20–40 秒 clip
- 預期限制：overlay/nowcast 校準 OK；但 forecast/backtest 很容易因為 bins 太少而評估為空（或不具統計意義）。
- 建議：降低 `forecast_bin_seconds`（例如 10–30 秒）讓 bins 變多，或改用 2–5 分鐘 clip。

### Common problems & fixes
- `too_short=true` / `very_short=true`：clip 太短；降低 `forecast_bin_seconds` 或換更長 clip。
- `shaky=true`：晃動會讓 tracking/速度/停滯更噪；優先改善拍攝穩定性，並用 overlay 人眼確認。
- 方向 gating 不對（in/out 顛倒或幾乎都 0）：用 preview 檢查 entry/exit line 與 `*_direction`，必要時先設 `ANY` 再收斂。
- recommendation 沒事件：通常是 thresholds 對你的 ROI scale 太高；調整 config 內的 thresholds。
- forecast eval 為空/NaN：bins 不足或序列太短；降低 bin size 或使用更長 clip。

### （Optional）Vision 評估（MAE/MAPE vs 人工 occupancy）
當你在 `manual_labels.csv` 填好 `roi_occupancy_manual` 後，可用：
```bash
python scripts/05_vision_eval.py --config configs/mobile_cam1.yaml
```

主要輸出欄位（metrics CSV）：
- `timestamp_start`, `timestamp_end`, `occupancy`, `inflow`, `outflow`, `avg_speed`, `stagnation_ratio`

## Local Interactive UI（beginner-friendly）

如果你希望「像使用者操作手冊一樣」一步一步執行，不想手打很多指令，可以用本機 UI。

功能重點：
- 本機執行，不會自動發佈到 GitHub/網路
- 依 PRD runbook 引導：Sanity → First Frame → QC → Preview → Run All
- 顯示每一步的實際 CLI 指令與執行日誌
- 一鍵跑 core flow（1→5）與 packaging flow（6→8）

### 啟動方式

```bash
python scripts/34_launch_ui.py
```

Launcher 會先執行 pre-flight 檢查（Python 版本、Streamlit、Ultralytics），再啟動 Streamlit。
若只想驗證環境而不啟動 UI：

```bash
python scripts/34_launch_ui.py --check
```

啟動後在瀏覽器打開 Streamlit 顯示的本機網址（通常是 `http://localhost:8501`）。

### Streamlit 設定（`.streamlit/config.toml`）

Repo 內附一份範本：`.streamlit/config.toml`。常用設定：

```toml
[server]
# 上傳檔案大小上限（MB）。預設 200 MB。
# 若你的影片超過此限制，請調高：
maxUploadSize = 500

headless = true

[browser]
gatherUsageStats = false
```

> 若你沒有 `.streamlit/config.toml`，Streamlit 會使用內建預設值（上傳上限 200 MB）。
> 也可以用 UI 的 Video input method → "Use local file path" 來完全跳過上傳大小限制。

### Deploy to Streamlit Community Cloud

QueueFlow 支援一鍵部署到 [Streamlit Community Cloud](https://streamlit.io/cloud)：

1. 將 repo push 到 GitHub（public 或 private + Streamlit Cloud 授權）。
2. 在 Streamlit Cloud 新建 app，**Main file path** 設為 `queueflow/scripts/33_local_ui.py`。
3. 部署後，UI 自動偵測 cloud 環境（`is_cloud_runtime()`），會：
   - 停用「Use local file path」（雲端無法存取用戶端檔案系統）
   - 只保留 Upload + Demo 模式
   - 顯示上傳大小限制警告（預設 200 MB）
4. `packages.txt` 已設定安裝 `ffmpeg`（Community Cloud 的 apt 套件機制）。

詳細部署指南請參考 [docs/deploy_streamlit_cloud.md](docs/deploy_streamlit_cloud.md)。

> **注意**：Community Cloud 使用 ephemeral disk，重啟後所有上傳的影片和輸出都會遺失。
> 在同一 session 內，run history 和結果會正常保留。

### Build ID（部署驗證）

頁面標題下方會顯示 Build ID banner：
```
Build abc1234 · 2026-02-23T12:00:00Z · Streamlit 1.38.0 · Ultralytics 8.2.0
```
- **git SHA** 應與最新 commit 一致。
- **build_time_utc** 應為近期時間。
- 若 SHA 過舊，到 Manage app → Reboot app 強制重建。
- 完整 build info 可在 🩺 Doctor → Build info 查看。

### Doctor 診斷（UI 內建）

UI 頂部有 **🩺 Doctor** expander，顯示：
- Python / Streamlit / Ultralytics / OpenCV 版本
- ffmpeg 是否可用
- 上傳大小上限與 config.toml 指引
- Runtime uploads / outputs 目錄路徑（repo-relative，不洩漏絕對路徑）
- Build info（git SHA、build time、版本、build source）
- 常見問題修復建議

### 先準備什麼（what to upload / place）

- **快速體驗（不需要私人影片）**：直接選 `configs/demo_voa_queue.yaml`
- **自己的影片**：把檔案放到 `data/raw_videos/`，再把 config 的 `input_video_path` 指到該檔案
- UI 會顯示 config 檢查（`video_id`、`input_video_path` 是否存在、`output_dir`）

### 每一步會發生什麼（what will happen）

- `Sanity`：驗證 config 與路徑是否可用
- `First Frame`：輸出 `first_frame.jpg` 給 ROI/線段校準
- `QC`：輸出 QC JSON（too_short/shaky 等提示）
- `Preview`：輸出 overlay 預覽短片
- `Run All`：產生 metrics/forecast/recommend/report
- `Write-up`：產生 `docs/thesis/*.md`
- `Appendix`：產生 appendix folder + zip
- `Local Release Assets`：產生穩定檔名 `appendix_pack.zip`、`thesis_results.zip`

### 現場模式（手機拍完直接上傳）

UI 提供 **On-location mode**：
- 上傳手機影片（mp4/mov/webm 等）
- UI 會把影片存到 `data/raw_videos/on_location_uploads/`
- UI 會從 `configs/mobile_cam1.yaml` 產生一份 runtime config 到 `configs/runtime_uploads/`
- 一鍵自動跑：`Sanity → QC → Preview → Run All`
- 可選：同一鍵再接 `Write-up → Appendix → Local Release Assets`

跑完後 UI 會直接顯示：
- 目前 headcount（最新 `occupancy`）
- 下一步 forecast（`occupancy_pred`）
- busy / relief 情境 forecast
- 對應輸出檔位置（metrics/forecast/report）
- 若啟用 packaging，還會顯示 appendix / stable zip 的路徑摘要
- 可下載 `report_card.md` 與 `report_card.json`（最新 run 摘要卡）

### Run history timeline（UI）

UI 底部會顯示 on-location runs 的歷史表（最新在前），包含：
- `headcount_now`
- `forecast_next` / `forecast_busy` / `forecast_relief`
- `output_dir`

可用 `video_id` 關鍵字與日期範圍（`YYYYMMDD`）做篩選，並可下載目前篩選結果為 CSV（`on_location_run_history.csv`）。

並支援選兩筆 run 做 quick compare（顯示 B-A 差值）。

### UI 內可執行的步驟

1. Sanity Check
2. Export First Frame
3. Video QC
4. Overlay Preview
5. End-to-End Pipeline（`run_all.py`）
6. Generate Thesis Write-up
7. Build Appendix Pack（本機預設 `--docx=off --pdf=off`）
8. Prepare Local Release Assets（輸出穩定檔名 zip）

### 隱私提醒

- 只分享衍生輸出（metrics/report/appendix/results zip）。
- 不要把 raw videos / private manifests 發佈出去。

