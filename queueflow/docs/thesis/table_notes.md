# Table Notes

General notes: values are derived from QueueFlow outputs. Units and binning parameters depend on the run configuration; tables report counts (people), rates (people per bin), and error metrics (e.g., MAE/MAPE) where applicable. Probability notes are omitted unless p-values are explicitly present.

## table_clip_summary.csv

Source: `data/processed/thesis_results/20260216_224309/tables/table_clip_summary.csv`

Columns:

- `clip_id`: Derived metric column (see pipeline definitions).
- `pipeline`: Derived metric column (see pipeline definitions).
- `status`: Derived metric column (see pipeline definitions).
- `warnings`: Derived metric column (see pipeline definitions).
- `elapsed_s`: Derived metric column (see pipeline definitions).
- `peak_occupancy`: Estimated number of people in ROI (count).
- `mean_occupancy`: Estimated number of people in ROI (count).
- `output_dir`: Derived metric column (see pipeline definitions).
- `report_md`: Derived metric column (see pipeline definitions).

Headline values (computed from CSV rows):

- elapsed_s (mean): 31.8
- elapsed_s (max): 31.8
- peak_occupancy (mean): 13.8
- peak_occupancy (max): 13.8

## table_latency_summary.csv

Source: `data/processed/thesis_results/20260216_224309/tables/table_latency_summary.csv`

Columns:

- `clip_id`: Derived metric column (see pipeline definitions).
- `pipeline`: Derived metric column (see pipeline definitions).
- `status`: Derived metric column (see pipeline definitions).
- `effective_fps`: Derived metric column (see pipeline definitions).
- `ms_decode`: Derived metric column (see pipeline definitions).
- `ms_detect`: Derived metric column (see pipeline definitions).
- `ms_track`: Derived metric column (see pipeline definitions).
- `ms_post`: Derived metric column (see pipeline definitions).
- `latency_json`: Latency in milliseconds (ms).

Headline values (computed from CSV rows):

- effective_fps (mean): 15.2
- effective_fps (max): 15.2
- ms_decode (mean): 2.33
- ms_decode (max): 2.33

## table_mot17_summary.csv

Source: `data/processed/thesis_results/20260216_224309/tables/table_mot17_summary.csv`

Columns:

- `type`: Derived metric column (see pipeline definitions).
- `sequence`: Derived metric column (see pipeline definitions).
- `occupancy_mae`: Mean Absolute Error (lower is better).
- `occupancy_mape`: Mean Absolute Percentage Error (lower is better; undefined when denominator is zero).
- `inflow_mae`: Mean Absolute Error (lower is better).
- `outflow_mae`: Mean Absolute Error (lower is better).
- `summary_json`: Derived metric column (see pipeline definitions).

Headline values (computed from CSV rows):

- occupancy_mae (mean): 15.5
- occupancy_mae (max): 19.5
- occupancy_mape (mean): 0.543
- occupancy_mape (max): 0.726

