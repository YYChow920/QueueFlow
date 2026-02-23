from __future__ import annotations

from dataclasses import dataclass


@dataclass
class BinnedMetricsRow:
    timestamp_start: float
    timestamp_end: float
    occupancy: float
    inflow: float
    outflow: float
    avg_speed: float
    stagnation_ratio: float


def bin_metrics_rows(rows: list[dict[str, float]], *, bin_seconds: int) -> list[dict[str, float]]:
    """Aggregate window-level metrics rows into larger fixed bins.

    Expected input row keys (from the vision pipeline metrics CSV):
    - timestamp_start, timestamp_end (seconds)
    - occupancy (mean over the window)
    - inflow, outflow (counts over the window)
    - avg_speed, stagnation_ratio (means over the window)

    Aggregation semantics:
    - occupancy/avg_speed/stagnation_ratio: time-weighted mean within each bin
    - inflow/outflow: proportional allocation by overlap duration (float)

    Notes:
    - This implementation supports partial overlaps (even though typical configs align).
    - Bins with no overlap are omitted.
    """

    if bin_seconds <= 0:
        raise ValueError("bin_seconds must be > 0")

    # Normalize + validate
    normalized: list[BinnedMetricsRow] = []
    for r in rows:
        start = float(r["timestamp_start"])
        end = float(r["timestamp_end"])
        if end <= start:
            raise ValueError("timestamp_end must be > timestamp_start")
        normalized.append(
            BinnedMetricsRow(
                timestamp_start=start,
                timestamp_end=end,
                occupancy=float(r.get("occupancy", 0.0)),
                inflow=float(r.get("inflow", 0.0)),
                outflow=float(r.get("outflow", 0.0)),
                avg_speed=float(r.get("avg_speed", 0.0)),
                stagnation_ratio=float(r.get("stagnation_ratio", 0.0)),
            )
        )

    if not normalized:
        return []

    bins: dict[int, dict[str, float]] = {}

    for r in normalized:
        duration = r.timestamp_end - r.timestamp_start

        # iterate bins overlapped by this row interval
        first_bin = int(r.timestamp_start // bin_seconds)
        last_bin = int((r.timestamp_end - 1e-9) // bin_seconds)
        for bin_index in range(first_bin, last_bin + 1):
            bin_start = float(bin_index * bin_seconds)
            bin_end = float((bin_index + 1) * bin_seconds)

            overlap_start = max(r.timestamp_start, bin_start)
            overlap_end = min(r.timestamp_end, bin_end)
            overlap = overlap_end - overlap_start
            if overlap <= 0:
                continue

            acc = bins.get(bin_index)
            if acc is None:
                acc = {
                    "timestamp_start": bin_start,
                    "timestamp_end": bin_end,
                    "_overlap_s": 0.0,
                    "_occupancy_x_s": 0.0,
                    "_avg_speed_x_s": 0.0,
                    "_stagnation_x_s": 0.0,
                    "inflow": 0.0,
                    "outflow": 0.0,
                }
                bins[bin_index] = acc

            acc["_overlap_s"] += overlap
            acc["_occupancy_x_s"] += r.occupancy * overlap
            acc["_avg_speed_x_s"] += r.avg_speed * overlap
            acc["_stagnation_x_s"] += r.stagnation_ratio * overlap

            frac = overlap / duration
            acc["inflow"] += r.inflow * frac
            acc["outflow"] += r.outflow * frac

    out: list[dict[str, float]] = []
    for bin_index in sorted(bins.keys()):
        acc = bins[bin_index]
        overlap_s = acc.pop("_overlap_s")
        occ = acc.pop("_occupancy_x_s") / overlap_s
        avg_speed = acc.pop("_avg_speed_x_s") / overlap_s
        stagnation = acc.pop("_stagnation_x_s") / overlap_s

        out.append(
            {
                "timestamp_start": float(acc["timestamp_start"]),
                "timestamp_end": float(acc["timestamp_end"]),
                "occupancy": float(occ),
                "inflow": float(acc["inflow"]),
                "outflow": float(acc["outflow"]),
                "avg_speed": float(avg_speed),
                "stagnation_ratio": float(stagnation),
            }
        )

    return out
