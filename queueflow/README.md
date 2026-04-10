# QueueFlow

QueueFlow is a local queue-analysis workflow for short videos:
1. launch the Streamlit UI,
2. upload one queue video,
3. run the end-to-end pipeline,
4. review preview, metrics, forecast, recommendations, and report,
5. download artifacts.

## Quick Start

Run from the project root (`queueflow/`):

```bash
python -m venv .venv
source .venv/bin/activate
pip install --upgrade pip
pip install streamlit ultralytics opencv-python numpy pyyaml supervision
python scripts/launch_ui.py
```

Pre-flight checks only:

```bash
python scripts/launch_ui.py --check
```

## Main Entry Points

- `scripts/launch_ui.py`: environment checks + Streamlit launcher
- `scripts/local_ui.py`: local demo UI
- `scripts/run_pipeline.py`: CLI pipeline for vision/forecast/recommend/report
- `configs/mobile_cam1.yaml`: template config used for upload-driven runs
- `scripts/ui_workflow_files.py`: upload/runtime-config/output discovery helpers
- `scripts/ui_metrics.py`: UI-side metrics and forecast helpers

## CLI Pipeline (Without UI)

Run all `configs/*.yaml`:

```bash
python scripts/run_pipeline.py
```

Run specific config(s):

```bash
python scripts/run_pipeline.py --config configs/mobile_cam1.yaml
```

Generate markdown report only:

```bash
python scripts/run_pipeline.py --config configs/mobile_cam1.yaml --report-only
```

## Output Paths

- uploaded videos: `data/raw_videos/runtime_uploads/`
- generated runtime configs: `configs/runtime_uploads/`
- processed outputs: `data/processed/on_location_<run_id>/`

Typical generated files in each run folder:

- `preview_<video_id>.mp4`
- `metrics_<video_id>.csv`
- `forecast_<video_id>.csv`
- `recommendations_<video_id>.csv`
- `recommendations_<video_id>.json`
- `report_<video_id>.md`
- `latency_profile_<video_id>.json`

## Documentation

- `docs/quick_start.md`
- `docs/method_overview.md`
- `docs/intro_md.md`

## Notes

- Runtime folders under `data/` and `configs/runtime_uploads/` are generated automatically.
- The source folder is currently named `src.` (with a trailing dot), and scripts already resolve this path internally.
