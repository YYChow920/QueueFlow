from __future__ import annotations

"""Forecast rate estimation utilities.

Report linkage:
- Chapter 4.6: estimate short-horizon inflow/outflow rates from recent windows

Method note:
- This module estimates local (near-term) queue dynamics from recent observed
    windows, consistent with the proof-of-concept short-horizon forecasting scope.
"""

from dataclasses import dataclass


@dataclass(frozen=True)
class RateEstimate:
    # Estimated queue rates in people/second:
    # lambda_in_per_s: arrivals joining queue
    # mu_out_per_s: departures being served/leaving queue
    lambda_in_per_s: float
    mu_out_per_s: float
    window_used_seconds: int


def estimate_rates_from_windows(
    metrics_rows: list[dict[str, float]],
    *,
    window_seconds: int,
    lookback_seconds: int,
) -> RateEstimate:
    """Estimate arrival/service rates from recent aggregated metric windows.

    Args:
        metrics_rows: list of metrics rows with at least {timestamp_end, inflow, outflow}.
        window_seconds: aggregation window size in seconds.
        lookback_seconds: how far back (in seconds) to use for estimating rates.

    Returns:
        RateEstimate with lambda (inflow rate) and mu (outflow rate) in people per second.

    Notes:
        This assumes inflow/outflow are counts per window.

    Interpretation:
        The returned rates are operationally local estimates (not long-horizon
        behavioral parameters), intended for immediate queue projection.
    """
    # Short lookback emphasizes near-term operational responsiveness.
    if window_seconds <= 0:
        raise ValueError("window_seconds must be > 0")
    if lookback_seconds <= 0:
        raise ValueError("lookback_seconds must be > 0")
    if not metrics_rows:
        raise ValueError("metrics_rows is empty")

    # Convert lookback duration into a count of recent windows.
    n_windows = max(1, int(round(lookback_seconds / float(window_seconds))))
    recent = metrics_rows[-n_windows:]

    # Aggregate observed counts across the selected recent horizon.
    inflow_total = sum(float(r.get("inflow", 0.0)) for r in recent)
    outflow_total = sum(float(r.get("outflow", 0.0)) for r in recent)

    seconds_used = int(len(recent) * window_seconds)
    if seconds_used <= 0:
        raise ValueError("insufficient data to estimate rates")

    # Normalize counts by effective observed seconds to obtain per-second rates.
    return RateEstimate(
        lambda_in_per_s=float(inflow_total) / float(seconds_used),
        mu_out_per_s=float(outflow_total) / float(seconds_used),
        window_used_seconds=seconds_used,
    )
