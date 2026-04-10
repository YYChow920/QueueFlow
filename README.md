# QueueFlow

QueueFlow is a local-first queue analytics system that turns short videos into actionable queue insights.

It provides:
- Occupancy estimation (how many people are in queue now)
- Flow estimation (inflow/outflow trend)
- Short-horizon forecast (next 10/20/30 minutes)
- Rule-based recommendations for queue operations
- Auto-generated artifacts (preview video, CSV metrics, forecast tables, JSON recommendations, markdown report)

This repository is organized as a productized workflow for demo and real-world iteration, centered on the active application under [queueflow/](queueflow).

## What This Product Is About

QueueFlow helps teams answer practical queue-management questions:
- Is congestion getting better or worse?
- Do we need to open another counter/line now?
- What should operators do in the next 30 minutes?

Instead of only showing detections, QueueFlow converts vision outputs into operational metrics and recommendations.

## How It Works

1. Video input:
- Upload a short queue video in the local UI.

2. Vision stage:
- Detect and track people from video frames.
- Build per-window counts and movement signals.

3. Forecast stage:
- Bin metrics over time.
- Estimate rates and project queue states for near-term future.

4. Recommendation stage:
- Apply queue rules to generate plain-language suggestions.

5. Reporting stage:
- Produce downloadable artifacts for review and handoff.

## Project Layout

- [queueflow/](queueflow): active app, scripts, docs, configs, tests
- [queueflow/scripts/](queueflow/scripts): UI launcher, local UI, pipeline entry
- [queueflow/configs/](queueflow/configs): runtime templates and uploaded-run configs
- [queueflow/data/](queueflow/data): runtime uploads and processed outputs
- [queueflow/docs/](queueflow/docs): quick start and method documents
- [queueflow/tests/](queueflow/tests): workflow/core test cases

## Quick Start (Run Locally)

### 1. Clone

```bash
git clone https://github.com/YYChow920/QueueFlow.git
cd QueueFlow
```

### 2. Create environment

```bash
python -m venv .venv
source .venv/bin/activate
python -m pip install --upgrade pip
pip install -r queueflow/requirements.txt
```

### 3. Launch the UI

```bash
python queueflow/scripts/launch_ui.py
```

Optional check-only mode:

```bash
python queueflow/scripts/launch_ui.py --check
```

### 4. Use the product flow

1. Upload one short queue video.
2. Review the raw upload preview.
3. Run final demo flow.
4. Review analyzed preview, metrics, and forecast.
5. Download outputs.

## CLI Usage (Without UI)

Run pipeline using default configs:

```bash
python queueflow/scripts/run_pipeline.py
```

Run with a specific config:

```bash
python queueflow/scripts/run_pipeline.py --config queueflow/configs/mobile_cam1.yaml
```

Generate report only:

```bash
python queueflow/scripts/run_pipeline.py --config queueflow/configs/mobile_cam1.yaml --report-only
```

## Outputs You Will Get

Typical outputs are generated under:
- [queueflow/data/raw_videos/runtime_uploads/](queueflow/data/raw_videos/runtime_uploads)
- [queueflow/configs/runtime_uploads/](queueflow/configs/runtime_uploads)
- [queueflow/data/processed/](queueflow/data/processed)

Per run, you can expect files like:
- preview_<video_id>.mp4
- metrics_<video_id>.csv
- forecast_<video_id>.csv
- recommendations_<video_id>.csv
- recommendations_<video_id>.json
- report_<video_id>.md
- latency_profile_<video_id>.json

## Documentation

- Product quick start: [queueflow/docs/quick_start.md](queueflow/docs/quick_start.md)
- Method overview: [queueflow/docs/method_overview.md](queueflow/docs/method_overview.md)
- Intro notes: [queueflow/docs/intro_md.md](queueflow/docs/intro_md.md)
- App-level README: [queueflow/README.md](queueflow/README.md)

## Who This Is For

- Queue operations teams
- Site supervisors and event managers
- Researchers prototyping queue estimation + forecasting workflows

## Current Scope

- Local-first usage (macOS/Linux-style commands shown)
- Single-video analysis workflow
- Forecast horizon focused on near-term decisions

## License / Usage Note

If you plan to distribute or deploy publicly, add your preferred license and model/data usage policy in this repository.
