# Queue Projection Forecasting (Method Note)

## Goal
Provide a lightweight forecast mode (`forecast_mode: projection`) that works when data is limited (e.g., short handheld clips) by projecting occupancy forward using estimated rates.

## Inputs
- Binned historical series derived from metrics windows:
  - occupancy(t)
  - inflow(t)
  - outflow(t)
- Rate estimation window (seconds): `rate_estimation_window_seconds`
- Projection step (seconds): `projection_step_seconds`

## High-level approach
1. Estimate recent inflow/outflow rates from a trailing window.
2. Project occupancy forward with a simple mass-balance update:

$$\hat{O}_{t+\Delta} = \max\{0, \hat{O}_t + \lambda\Delta - \mu\Delta\}$$

where $\lambda$ is estimated inflow rate and $\mu$ is estimated outflow rate.

## Scenarios
Scenario multipliers let you stress-test expected conditions:
- `scenario_busy_lambda_multiplier`: increases inflow rate
- `scenario_relief_mu_multiplier`: increases outflow rate

## Notes / limitations
- This is not a calibrated physical model; it is intended for fast, interpretable forecasts.
- Projection quality depends on stable ROI/line placement and sufficient observed activity.
