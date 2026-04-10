# QueueFlow Method Overview

This document explains the core technical story of the final minimal project.

The reviewer-facing runtime path starts from `python scripts/launch_ui.py`, which opens the local UI and guides the upload-first demo flow.

## 1. Input video

QueueFlow starts from a short queue video uploaded through the local UI.

The system uses a configuration file to define:
- the input video path;
- the output directory;
- the queue region of interest (ROI);
- entry and exit lines used for flow estimation;
- forecast-related settings.

## 2. Person detection and tracking

QueueFlow detects people in video frames and then tracks them across frames.

The standard path uses:
- Ultralytics YOLO for person detection;
- a ByteTrack-based tracking path for identity continuity.

This lets the system move from frame-by-frame detections to queue-related measurements over time.

## 3. ROI occupancy, inflow, and outflow

The core queue logic is based on simple, explainable spatial rules.

- **Occupancy** means the number of tracked people inside the configured ROI.
- **Inflow** counts tracked objects crossing the entry line.
- **Outflow** counts tracked objects crossing the exit line.

These signals form the basic queue state used by the rest of the system and by the final UI summary cards.

## 4. Short-horizon forecast

After metrics are generated, QueueFlow produces a short-horizon forecast shown in the UI.

For the final demo surface, present this as a **4-row 30-minute forecast**: **now, +10 min, +20 min, +30 min**.

The project supports baseline and projection-style forecasting, but the final demo treats this as a small near-future forecast layer rather than a separate forecasting platform.

## 5. Preview and report outputs

QueueFlow produces outputs that make the analysis inspectable:
- an analysed preview video with ROI, lines, boxes, and IDs;
- metrics CSV outputs;
- forecast CSV outputs;
- recommendation outputs;
- a markdown report.

These outputs support a simple reviewer walkthrough and make the system easier to validate visually.

In the reviewer-facing UI, the main outputs to point at are:
- headcount results cards;
- the analysed preview video;
- the 4-row forecast table;
- the saved preview, metrics CSV, forecast CSV, and markdown report paths.

## 6. Core technical story in one line

The core method is:

**input video → person detection + tracking → ROI occupancy and flow estimation → short-horizon forecast → preview and report outputs**

## 7. Archive note

Historical evaluation, benchmark, and thesis-support material has been moved under `archive/` and is no longer part of the active final-demo path.
