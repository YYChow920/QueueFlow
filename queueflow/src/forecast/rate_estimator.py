from __future__ import annotations

from dataclasses import dataclass


@dataclass(frozen=True)
class RateEstimate:
    # people per second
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
    """
    if window_seconds <= 0:
        raise ValueError("window_seconds must be > 0")
    if lookback_seconds <= 0:
        raise ValueError("lookback_seconds must be > 0")
    if not metrics_rows:
        raise ValueError("metrics_rows is empty")

    n_windows = max(1, int(round(lookback_seconds / float(window_seconds))))
    recent = metrics_rows[-n_windows:]

    inflow_total = sum(float(r.get("inflow", 0.0)) for r in recent)
    outflow_total = sum(float(r.get("outflow", 0.0)) for r in recent)

    seconds_used = int(len(recent) * window_seconds)
    if seconds_used <= 0:
        raise ValueError("insufficient data to estimate rates")

    return RateEstimate(
        lambda_in_per_s=float(inflow_total) / float(seconds_used),
        mu_out_per_s=float(outflow_total) / float(seconds_used),
        window_used_seconds=seconds_used,
    )
