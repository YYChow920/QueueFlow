from __future__ import annotations

"""Short-horizon queue projection model.

Report linkage:
- Chapter 4.6: queue projection from estimated inflow/outflow rates
"""


def project_queue(
    *,
    n0: float,
    lambda_in_per_s: float,
    mu_out_per_s: float,
    horizon_seconds: int,
    step_seconds: int,
) -> list[dict[str, float]]:
    """Project queue occupancy forward using a simple fluid model.

    Model:
        N(t+Δ) = max(0, N(t) + (λ - μ) * Δ)

    Returns rows with {horizon_step, timestamp_start, timestamp_end, occupancy_pred}.
    Timestamps are relative offsets in seconds (caller can map to absolute times).
    """
    # Non-negative clamp reflects physical queue-size constraints.
    if horizon_seconds <= 0:
        raise ValueError("horizon_seconds must be > 0")
    if step_seconds <= 0:
        raise ValueError("step_seconds must be > 0")

    steps = int(horizon_seconds // step_seconds)
    if steps <= 0:
        raise ValueError("horizon_seconds too small for step_seconds")

    n = float(n0)
    rows: list[dict[str, float]] = []
    for h in range(1, steps + 1):
        start = float((h - 1) * step_seconds)
        end = float(h * step_seconds)
        n = max(0.0, n + (float(lambda_in_per_s) - float(mu_out_per_s)) * float(step_seconds))
        rows.append(
            {
                "horizon_step": float(h),
                "timestamp_start": start,
                "timestamp_end": end,
                "occupancy_pred": float(n),
            }
        )

    return rows
