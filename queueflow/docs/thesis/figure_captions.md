# Figure Captions

## Fig. 1. Queue occupancy over time

This figure shows the estimated number of people in the region of interest (ROI) across time bins. Occupancy is computed from tracking IDs and is reported as a count of people per time bin. Use this plot to identify periods of steady accumulation, clearing, and any transient spikes.

## Fig. 2. Inflow and outflow over time

This figure plots inflow and outflow counts across time bins, measured via virtual entry/exit lines. Positive flow indicates people entering the ROI and leaving it, respectively. Compare inflow vs outflow to understand net accumulation dynamics.

## Fig. 3. Latency breakdown by pipeline stage

This figure summarises end-to-end runtime latency by stage (e.g., ingest, detection/tracking, aggregation, forecasting, reporting). Latency is reported in milliseconds and reflects the feasibility of near-real-time updates at the chosen sampling rate. Use the stage breakdown to identify bottlenecks and optimisation targets.

## Fig. 4. Per-clip summary metrics

This figure compares derived metrics across evaluated clips (or clip–pipeline variants). It provides a compact overview for cross-clip consistency checks and highlights outliers that may reflect calibration differences or video conditions.

