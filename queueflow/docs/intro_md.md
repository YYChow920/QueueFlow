# QueueFlow Detailed Introduction and Instruction Guide

This document introduces the current QueueFlow VS Code workspace in detail:
- what each active file/folder is for,
- what has already been implemented,
- and how to run the project end-to-end.

This guide is written for the current active codebase under `queueflow/`.

## 1. Project Purpose (What this project does)

QueueFlow is a local demo system for queue video analysis. The intended user flow is:
1. Launch local Streamlit UI.
2. Upload a queue video.
3. Auto-generate a runtime config for that upload.
4. Run review + analysis steps (sanity, QC, preview, full pipeline).
5. Show output artifacts in UI:
   - preview video,
   - metrics,
   - 30-minute forecast table (Now, +10, +20, +30),
   - recommendations,
   - markdown report.

## 2. High-Level Folder Map

- `README.md`
  - Top-level project summary and official launcher command.

- `yolov8n.pt`
  - YOLO model weights file used for person detection.

- `configs/`
  - Static and runtime-generated YAML configurations.

- `data/`
  - Uploaded raw videos and processed outputs.

- `docs/`
  - Documentation for quick start, method overview, and this intro guide.

- `scripts/`
  - Launchers, UI, and workflow helper scripts.

- `src./`
  - Core numbered runtime modules (config, pipeline, preview, forecast, recommendation).

- `tests/`
  - Pytest test suite for workflow and core behavior.

## 3. Config Files

### `configs/mobile_cam1.yaml`
Template config used as baseline for demo runs.

### `configs/runtime_uploads/*.yaml`
Generated per upload/run. Created by UI workflow helper.
Key runtime overrides include:
- `input_video_path` -> uploaded video absolute path,
- `output_dir` -> `data/processed/on_location_<run_id>`,
- `forecast_bin_seconds` -> forced to 600,
- `forecast_horizon_seconds` -> default 1800 when missing.

## 4. Data Folders and Generated Artifacts

### Raw uploads
- `data/raw_videos/runtime_uploads/<YYYYMMDD>/<uuid>/<filename>`

### Processed outputs
- `data/processed/on_location_<run_id>/`

Typical generated files:
- `preview_<video_id>.mp4`
- `metrics_<video_id>.csv`
- `binned_metrics_<video_id>.csv`
- `forecast_<video_id>.csv`
- `recommendations_<video_id>.json`
- `recommendations_<video_id>.csv`
- `report_<video_id>.md`
- `latency_profile_<video_id>.json`
- `qc/video_qc_<video_id>.json`

## 5. Documentation Files

### `docs/quick_start.md`
Minimal launcher and demo flow.

### `docs/method_overview.md`
Method narrative: detection/tracking -> occupancy/flow -> short-horizon forecast.

### `docs/intro_md.md`
This complete guide.

## 6. Script Files (Entry Points and Helpers)

### `scripts/launch_ui.py`
Official launcher. It:
- checks Python version,
- checks Streamlit and Ultralytics availability,
- checks UI script path,
- starts Streamlit on `localhost:8501`,
- can run dry checks with `--check`.

### `scripts/local_ui.py`
Main Streamlit app. It handles:
- upload,
- runtime config generation,
- run readiness checks,
- calling analysis steps,
- showing preview/metrics/forecast/status cards,
- storing last run payload in session state.

### `scripts/run_pipeline.py`
End-to-end pipeline orchestrator and report writer.
- Runs vision -> forecast -> recommend sequence.
- Supports `--report-only` mode.
- Reads app-core module from numbered path (`src./2.app_core.py`).

### `scripts/ui_workflow_files.py`
Workflow helpers for UI and file handling:
- command builder for each step,
- upload persistence,
- runtime config generation,
- output discovery (`metrics`, `forecast`, `preview`, `report`),
- outputs ZIP creation,
- forecast table parsing,
- outcome summary.

### `scripts/ui_metrics.py`
UI-side metric/forecast helpers:
- headcount summary from metrics CSV,
- occupancy level classification,
- forecast summary,
- 30-minute projection generation,
- interpolation/resampling of forecast rows when needed.

## 7. Core Runtime Modules in `src./`

Note: this repo currently uses numbered files/folders under `src./`.

### `src./1.core.py`
Core configuration and shared runtime utilities:
- `QueueFlowConfig` dataclass,
- YAML config loading + validation,
- structured logging helpers,
- latency profile helpers,
- queue state badge logic.

### `src./2.app_core.py`
Main command dispatcher and pipeline implementation:
- review commands:
  - `review sanity`
  - `review qc`
  - `review preview`
- pipeline commands:
  - `pipeline vision`
  - `pipeline forecast`
  - `pipeline recommend`

This file integrates all numbered submodules and writes core artifacts.

### `src./3.preview/preview_core.py`
Preview/geometry/time-window logic:
- video frame reader with sampling,
- line crossing logic,
- point-in-polygon,
- Euclidean distance,
- window aggregation metrics.

### `src./3.preview/tracking.py`
Detection and tracking wrappers:
- YOLOv8 person detector (`ultralytics`),
- ByteTrack wrapper (`supervision`).

### `src./4.forecast/metrics_binning.py`
Time-bin aggregation for metrics windows.

### `src./4.forecast/rate_estimator.py`
Rate estimation from recent windows:
- lambda (inflow per second),
- mu (outflow per second).

### `src./4.forecast/queue_projection.py`
Queue projection model:
- `N(t+delta) = max(0, N(t) + (lambda - mu) * delta)`.

### `src./5.recommend/rules.py`
Rule-based recommendation generation:
- stagnation-high trigger,
- sustained net-inflow-imbalance trigger,
- persistence-step gating.

## 8. Test Files

### `tests/test_local_ui_workflow.py`
Focused workflow tests for local UI helper behavior.

### `tests/_workflow_suite_cases.py`
Large combined suite covering:
- artifact discovery,
- runtime config generation,
- metrics summary parsing,
- forecast parsing/summary,
- workflow utility behavior.

### `tests/_core_suite_cases.py`
Combined algorithm and geometry tests:
- window aggregation,
- binning,
- line crossing,
- ROI inclusion,
- queue projection/rate estimation.

## 9. What Has Been Implemented (Current Status)

The codebase already includes:
1. Local UI launcher with pre-flight checks and stable localhost launch flow.
2. Upload-first Streamlit workflow with runtime config generation.
3. Full vision pipeline (detect, track, occupancy/inflow/outflow/stagnation metrics).
4. Preview clip generation with overlay graphics.
5. Forecast generation from estimated rates plus scenario variants.
6. Recommendation rule engine and output serialization (JSON + CSV).
7. Report generation via pipeline script.
8. Artifact discovery helpers and output ZIP bundling.
9. Pytest suites for core logic and workflow behaviors.

## 10. Environment Setup (No requirements.txt currently found)

At the time of writing, this workspace does not include `requirements.txt`.
Use a virtual environment and install required packages manually.

From `queueflow/`:

```bash
python3 -m venv .venv
source .venv/bin/activate
pip install --upgrade pip
pip install streamlit ultralytics supervision opencv-python numpy pyyaml pytest
```

If your environment already works (for example `.venv` already exists), you can skip reinstalling.

## 11. How to Run

### A) Official UI launch (recommended)

From `queueflow/`:

```bash
source .venv/bin/activate
python scripts/launch_ui.py
```

Then open the URL shown in terminal (normally `http://localhost:8501`).

### B) Dry pre-flight check only

```bash
source .venv/bin/activate
python scripts/launch_ui.py --check
```

### C) Direct local UI script (if needed)

```bash
source .venv/bin/activate
python scripts/local_ui.py
```

### D) Run full pipeline from command line (without UI)

```bash
source .venv/bin/activate
python scripts/run_pipeline.py --config configs/mobile_cam1.yaml
```

### E) Run specific app-core commands

```bash
source .venv/bin/activate
python src./2.app_core.py review sanity --config configs/mobile_cam1.yaml
python src./2.app_core.py review qc --config configs/mobile_cam1.yaml
python src./2.app_core.py review preview --config configs/mobile_cam1.yaml --max-seconds 10
python src./2.app_core.py pipeline vision --config configs/mobile_cam1.yaml
python src./2.app_core.py pipeline forecast --config configs/mobile_cam1.yaml
python src./2.app_core.py pipeline recommend --config configs/mobile_cam1.yaml
```

## 12. How to Run Tests

From `queueflow/`:

```bash
source .venv/bin/activate
pytest -q
```

You can also run only one test file, for example:

```bash
pytest -q tests/test_local_ui_workflow.py
```

## 13. Practical Notes and Known Layout Details

1. The active runtime code uses `src./` with numbered module names, and scripts dynamically import from those paths.
2. Tests include imports like `src.core` and `src.forecast.*`; ensure your local environment/path mapping is consistent with your current test setup.
3. Runtime upload and output folders are generated automatically by the UI workflow.
4. Keep `yolov8n.pt` in project root or update detector path in config.
5. Use short clips (MP4/H.264 recommended) for faster demo runs.

## 14. Quick End-to-End Demo Checklist

1. Activate `.venv`.
2. Run `python scripts/launch_ui.py`.
3. Upload short queue video.
4. Confirm upload preview is visible.
5. Click run analysis button in UI.
6. Verify output cards, forecast table, and preview video.
7. Download generated outputs from UI if needed.

---
Last updated: 2026-03-20
