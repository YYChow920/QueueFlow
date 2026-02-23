# Evaluation

- Build time: 2026-02-17T20:43:13.590406
- Results pack: `data/processed/thesis_results/20260216_224309`

## Evaluation Setup

Evaluation outputs are generated from derived artefacts produced by QueueFlow. The write-up references the public demo clip pipeline outputs and (where present) MOT17 benchmark summaries. No raw video paths or private manifests are included in this document.

## Metrics

We report queue-counting accuracy using error metrics such as MAE and MAPE where available. For forecasting, we use standard prediction-error measures (e.g., RMSE/MAPE) when a backtest artefact exists. Latency is summarised to assess whether the pipeline can support practical update intervals under the chosen sampling configuration.

## Results Summary

Key highlights from the generated figures and tables:

- From `data/processed/thesis_results/20260216_224309/tables/table_clip_summary.csv`:
  - elapsed_s (mean): 31.8
  - elapsed_s (max): 31.8
  - peak_occupancy (mean): 13.8
  - peak_occupancy (max): 13.8
- From `data/processed/thesis_results/20260216_224309/tables/table_latency_summary.csv`:
  - effective_fps (mean): 15.2
  - effective_fps (max): 15.2
  - ms_decode (mean): 2.33
  - ms_decode (max): 2.33
- From `data/processed/thesis_results/20260216_224309/tables/table_mot17_summary.csv`:
  - occupancy_mae (mean): 15.5
  - occupancy_mae (max): 19.5
  - occupancy_mape (mean): 0.543
  - occupancy_mape (max): 0.726

Figures referenced in this pack:

- Fig. 1: fig_01_occupancy_timeseries.pdf
- Fig. 2: fig_02_inout_timeseries.pdf
- Fig. 3: fig_03_latency_breakdown.pdf
- Fig. 4: fig_04_clip_summary_bar.pdf

## Limitations

Several factors can affect evaluation quality: handheld shake can degrade tracking stability; ROI and line calibration influence counts; and very short clips may yield too few bins for robust forecasting backtests. Accordingly, results should be interpreted as derived estimates conditioned on the calibration and video conditions.

## Benchmark Appendix Summary

If present, MOT17 benchmark summaries are included as derived JSON artefacts and summarised here at a high level.

- MOT17 labels-only: sequence=MOT17-02-SDP
- MOT17 full images: sequence=MOT17-02-SDP
- MOT17 full images: sequence=MOT17-02-SDP
