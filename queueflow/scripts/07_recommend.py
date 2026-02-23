from __future__ import annotations

import argparse
import csv
import json
import sys
from dataclasses import asdict
from pathlib import Path

# Allow running from repo root
sys.path.append(str(Path(__file__).resolve().parents[1] / "src"))

from recommend.rules import RecommendationEvent, generate_recommendations
from utils.config import load_config
from utils.logging import info, setup_logging, warn


def _repo_relative_path(path: Path) -> str:
    repo_root = Path(__file__).resolve().parents[1]
    try:
        return path.resolve().relative_to(repo_root).as_posix()
    except Exception:
        return str(path)


def _read_last_metrics_row(metrics_path: Path) -> dict[str, float]:
    with metrics_path.open("r", encoding="utf-8", newline="") as f:
        reader = csv.DictReader(f)
        last: dict[str, str] | None = None
        for r in reader:
            last = r
    if last is None:
        raise ValueError("metrics CSV is empty")

    return {
        "timestamp_end": float(last["timestamp_end"]),
        "occupancy": float(last.get("occupancy", 0.0)),
        "stagnation_ratio": float(last.get("stagnation_ratio", 0.0)),
        "inflow": float(last.get("inflow", 0.0)),
        "outflow": float(last.get("outflow", 0.0)),
    }


def _read_forecast_rows(forecast_path: Path) -> list[dict[str, float]]:
    with forecast_path.open("r", encoding="utf-8", newline="") as f:
        reader = csv.DictReader(f)
        out: list[dict[str, float]] = []
        for r in reader:
            out.append(
                {
                    "horizon_step": float(r.get("horizon_step", 0.0)),
                    "timestamp_end": float(r.get("timestamp_end", 0.0)),
                    "occupancy_pred": float(r.get("occupancy_pred", 0.0)),
                    "inflow_pred": float(r.get("inflow_pred", 0.0)),
                    "outflow_pred": float(r.get("outflow_pred", 0.0)),
                }
            )
    return out


def _write_json(path: Path, payload: dict) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(payload, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")


def _write_csv(path: Path, rows: list[dict[str, object]], fieldnames: list[str]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8", newline="") as f:
        w = csv.DictWriter(f, fieldnames=fieldnames)
        w.writeheader()
        for r in rows:
            w.writerow({k: r.get(k, "") for k in fieldnames})


def main() -> int:
    setup_logging()

    parser = argparse.ArgumentParser(description="QueueFlow Phase 6: recommendations")
    parser.add_argument("--config", required=True)
    parser.add_argument(
        "--metrics-input-path",
        default=None,
        help="Optional override metrics CSV path (e.g., output_dir/metrics_solutions_<video_id>.csv)",
    )
    args = parser.parse_args()

    cfg = load_config(args.config)
    video_id = cfg.input_video_path.stem

    metrics_path = (
        Path(args.metrics_input_path).resolve()
        if args.metrics_input_path is not None
        else (cfg.output_dir / f"metrics_{video_id}.csv").resolve()
    )
    forecast_path = (cfg.output_dir / f"forecast_{video_id}.csv").resolve()

    if not metrics_path.exists():
        raise SystemExit(f"metrics CSV not found: {metrics_path}")
    if not forecast_path.exists():
        warn("recommend_no_forecast", video_id=video_id, forecast_path=str(forecast_path))
        raise SystemExit(
            f"forecast CSV not found: {forecast_path} (run scripts/06_run_forecast.py first)"
        )

    last_metrics = _read_last_metrics_row(metrics_path)
    forecast_rows = _read_forecast_rows(forecast_path)

    events = generate_recommendations(
        current_time_s=float(last_metrics["timestamp_end"]),
        current_occupancy=float(last_metrics["occupancy"]),
        current_stagnation_ratio=float(last_metrics["stagnation_ratio"]),
        forecast_rows=forecast_rows,
        occupancy_high_threshold=float(cfg.recommend_occupancy_high_threshold),
        net_inflow_threshold=float(cfg.recommend_net_inflow_threshold),
        stagnation_threshold=float(cfg.recommend_stagnation_threshold),
        persistence_steps=int(cfg.recommend_persistence_steps),
    )

    recs_path = (cfg.output_dir / f"recommendations_{video_id}.json").resolve()
    payload = {
        "video_id": video_id,
        "inputs": {
            "metrics_csv": _repo_relative_path(metrics_path),
            "forecast_csv": _repo_relative_path(forecast_path),
        },
        "current": last_metrics,
        "thresholds": {
            "recommend_occupancy_high_threshold": cfg.recommend_occupancy_high_threshold,
            "recommend_net_inflow_threshold": cfg.recommend_net_inflow_threshold,
            "recommend_stagnation_threshold": cfg.recommend_stagnation_threshold,
            "recommend_persistence_steps": cfg.recommend_persistence_steps,
        },
        "events": [asdict(e) for e in events],
    }
    _write_json(recs_path, payload)

    summary_rows: list[dict[str, object]] = []
    for e in events:
        summary_rows.append(
            {
                "event_time_s": e.event_time_s,
                "horizon_step": e.horizon_step,
                "trigger_type": e.trigger_type,
                "recommended_action": e.recommended_action,
                "reason": e.reason,
            }
        )

    summary_csv = (cfg.output_dir / f"recommendations_{video_id}.csv").resolve()
    _write_csv(
        summary_csv,
        summary_rows,
        ["event_time_s", "horizon_step", "trigger_type", "recommended_action", "reason"],
    )

    info(
        "recommendations_done",
        video_id=video_id,
        n_events=len(events),
        recommendations_json=str(recs_path),
        recommendations_csv=str(summary_csv),
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
