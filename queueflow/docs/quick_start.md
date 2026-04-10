# QueueFlow Quick Start

This is the shortest guide for the final local demo path.

## 1. Start the app

From the `queueflow/` folder:

```bash
python -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
python scripts/launch_ui.py
```

Keep the launcher terminal open and open the exact localhost URL it prints.

## 2. Run the demo

1. Upload a short queue video.
2. Check the raw uploaded preview.
3. Click **Run final demo flow**.
4. Review the analysed preview, queue metrics, and forecast.
5. Download the outputs.

## 3. Where files go

- uploads: `data/raw_videos/runtime_uploads/`
- runtime configs: `configs/runtime_uploads/`
- outputs: `data/processed/on_location_<run_id>/`

Main outputs:

- `preview_<video_id>.mp4`
- `metrics_<video_id>.csv`
- `forecast_<video_id>.csv`
- `report_<video_id>.md`

## 4. If something fails

- Run `python scripts/launch_ui.py --check`.
- Use a short MP4/H.264 clip.
- Re-upload the video if the runtime config says the uploaded file is missing.
