from __future__ import annotations

"""Rule-based operational recommendation layer.

Report linkage:
- Chapter 1.3 and 4.6: convert forecasted queue states into actionable guidance
"""

from dataclasses import dataclass


@dataclass(frozen=True)
class RecommendationEvent:
    event_time_s: float
    horizon_step: int
    trigger_type: str
    input_values: dict[str, float]
    threshold_values: dict[str, float]
    recommended_action: str
    reason: str


def _persistence_first_index(mask: list[bool], *, k: int) -> int | None:
    # Debounce noisy single-step triggers by requiring k consecutive positives.
    if k <= 0:
        raise ValueError("k must be > 0")
    run = 0
    for i, ok in enumerate(mask):
        run = run + 1 if ok else 0
        if run >= k:
            return i
    return None


def generate_recommendations(
    *,
    current_time_s: float,
    current_occupancy: float,
    current_stagnation_ratio: float,
    forecast_rows: list[dict[str, float]],
    occupancy_high_threshold: float,
    net_inflow_threshold: float,
    stagnation_threshold: float,
    persistence_steps: int,
) -> list[RecommendationEvent]:
    """Generate rule-based recommendations from current metrics + forecast rows.

    forecast_rows should include keys:
    - horizon_step, timestamp_end, occupancy_pred, inflow_pred, outflow_pred
    """

    # Recommendation policy is intentionally transparent (threshold + persistence)
    # to stay explainable for non-technical operations stakeholders.
    events: list[RecommendationEvent] = []

    # Trigger: current stagnation already high (immediate action)
    if current_stagnation_ratio >= stagnation_threshold and current_occupancy >= occupancy_high_threshold:
        events.append(
            RecommendationEvent(
                event_time_s=float(current_time_s),
                horizon_step=0,
                trigger_type="STAGNATION_HIGH",
                input_values={
                    "current_occupancy": float(current_occupancy),
                    "current_stagnation_ratio": float(current_stagnation_ratio),
                },
                threshold_values={
                    "occupancy_high_threshold": float(occupancy_high_threshold),
                    "stagnation_threshold": float(stagnation_threshold),
                },
                recommended_action="Increase service capacity / manage crowd flow now",
                reason="High stagnation suggests congestion while occupancy is already high.",
            )
        )

    if not forecast_rows:
        return events

    net_inflows = [float(r.get("inflow_pred", 0.0) - r.get("outflow_pred", 0.0)) for r in forecast_rows]
    occ_preds = [float(r.get("occupancy_pred", 0.0)) for r in forecast_rows]

    mask = [
        (ni >= net_inflow_threshold) and (occ >= occupancy_high_threshold)
        for ni, occ in zip(net_inflows, occ_preds)
    ]

    idx = _persistence_first_index(mask, k=persistence_steps)
    if idx is not None:
        r = forecast_rows[idx]
        events.append(
            RecommendationEvent(
                event_time_s=float(r.get("timestamp_end", current_time_s)),
                horizon_step=int(r.get("horizon_step", idx + 1)),
                trigger_type="NET_INFLOW_IMBALANCE",
                input_values={
                    "occupancy_pred": float(r.get("occupancy_pred", 0.0)),
                    "inflow_pred": float(r.get("inflow_pred", 0.0)),
                    "outflow_pred": float(r.get("outflow_pred", 0.0)),
                    "net_inflow_pred": float(net_inflows[idx]),
                },
                threshold_values={
                    "occupancy_high_threshold": float(occupancy_high_threshold),
                    "net_inflow_threshold": float(net_inflow_threshold),
                    "persistence_steps": float(persistence_steps),
                },
                recommended_action="Open additional counters / deploy staff before congestion",
                reason="Forecast shows sustained inflow > outflow while occupancy remains high.",
            )
        )

    return events
