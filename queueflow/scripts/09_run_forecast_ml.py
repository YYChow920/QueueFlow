from __future__ import annotations

import argparse
import csv
import json
import sys
from pathlib import Path

# Allow running from repo root
sys.path.append(str(Path(__file__).resolve().parents[1] / "src"))

from timeseries.backtesting import walk_forward_backtest
from timeseries.binning import bin_metrics_rows
from timeseries.features import make_lag_features, recursive_forecast_last_window
from timeseries.model_ridge import RidgeRegressor
from utils.config import load_config
from utils.logging import info, setup_logging, warn


def _read_metrics_csv(path: Path) -> list[dict[str, float]]:
    with path.open("r", encoding="utf-8", newline="") as f:
        reader = csv.DictReader(f)
        rows: list[dict[str, float]] = []
        for r in reader:
            rows.append(
                {
                    "timestamp_start": float(r["timestamp_start"]),
                    "timestamp_end": float(r["timestamp_end"]),
                    "occupancy": float(r.get("occupancy", 0.0)),
                    "inflow": float(r.get("inflow", 0.0)),
                    "outflow": float(r.get("outflow", 0.0)),
                    "avg_speed": float(r.get("avg_speed", 0.0)),
                    "stagnation_ratio": float(r.get("stagnation_ratio", 0.0)),
                }
            )
    return rows


def _write_csv(path: Path, rows: list[dict[str, object]], fieldnames: list[str]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8", newline="") as f:
        w = csv.DictWriter(f, fieldnames=fieldnames)
        w.writeheader()
        for r in rows:
            w.writerow({k: r.get(k, "") for k in fieldnames})


def _write_json(path: Path, payload: dict) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(payload, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")


def _ridge_forecaster(series: list[float], *, lags: int, alpha: float, horizon: int) -> list[float]:
    X, y = make_lag_features(series, lags=lags)
    model = RidgeRegressor(alpha=alpha).fit(X, y)

    def predict_one_step(x: list[float]) -> float:
        return model.predict_one(x)

    return recursive_forecast_last_window(series, lags=lags, horizon=horizon, predict_one_step=predict_one_step)


def main() -> int:
    setup_logging()

    parser = argparse.ArgumentParser(description="QueueFlow Phase 5: ML forecasting (ridge regression)")
    parser.add_argument("--config", required=True)
    parser.add_argument("--lags", type=int, default=6)
    parser.add_argument("--alpha", type=float, default=1.0)
    args = parser.parse_args()

    cfg = load_config(args.config)
    video_id = cfg.input_video_path.stem

    metrics_path = (cfg.output_dir / f"metrics_{video_id}.csv").resolve()
    if not metrics_path.exists():
        raise SystemExit(f"metrics CSV not found: {metrics_path}")

    metrics_rows = _read_metrics_csv(metrics_path)
    binned_rows = bin_metrics_rows(metrics_rows, bin_seconds=cfg.forecast_bin_seconds)
    if not binned_rows:
        warn("ml_forecast_no_data", video_id=video_id, metrics_path=str(metrics_path))
        return 2

    bin_seconds = int(cfg.forecast_bin_seconds)
    horizon_steps = int((cfg.forecast_horizon_minutes * 60) // bin_seconds)
    if horizon_steps <= 0:
        raise SystemExit("forecast_horizon_minutes too small for forecast_bin_seconds")

    occ_series = [float(r["occupancy"]) for r in binned_rows]
    inflow_series = [float(r["inflow"]) for r in binned_rows]
    outflow_series = [float(r["outflow"]) for r in binned_rows]

    # Forecast (may fail if series too short)
    try:
        occ_pred = _ridge_forecaster(occ_series, lags=args.lags, alpha=args.alpha, horizon=horizon_steps)
        inflow_pred = _ridge_forecaster(inflow_series, lags=args.lags, alpha=args.alpha, horizon=horizon_steps)
        outflow_pred = _ridge_forecaster(outflow_series, lags=args.lags, alpha=args.alpha, horizon=horizon_steps)
    except ValueError as e:
        warn(
            "ml_forecast_insufficient_data",
            video_id=video_id,
            lags=args.lags,
            n_bins=len(binned_rows),
            error=str(e),
        )
        return 2

    last_bin_end = float(binned_rows[-1]["timestamp_end"])
    forecast_rows: list[dict[str, object]] = []
    for h in range(1, horizon_steps + 1):
        start = last_bin_end + (h - 1) * bin_seconds
        end = last_bin_end + h * bin_seconds
        forecast_rows.append(
            {
                "horizon_step": h,
                "timestamp_start": start,
                "timestamp_end": end,
                "occupancy_pred": float(occ_pred[h - 1]),
                "inflow_pred": float(inflow_pred[h - 1]),
                "outflow_pred": float(outflow_pred[h - 1]),
            }
        )

    forecast_path = (cfg.output_dir / f"forecast_ml_{video_id}.csv").resolve()
    _write_csv(
        forecast_path,
        forecast_rows,
        [
            "horizon_step",
            "timestamp_start",
            "timestamp_end",
            "occupancy_pred",
            "inflow_pred",
            "outflow_pred",
        ],
    )

    # Walk-forward backtesting (same protocol as Phase 4)
    timestamps_end = [float(r["timestamp_end"]) for r in binned_rows]
    min_train_size = max(args.lags + 1, 6)

    def forecaster(train: list[float], horizon: int) -> list[float]:
        return _ridge_forecaster(train, lags=args.lags, alpha=args.alpha, horizon=horizon)

    eval_dir = (cfg.output_dir / "eval").resolve()
    summary: dict[str, dict[str, float | None]] = {}

    for name, series in [("occupancy", occ_series), ("inflow", inflow_series), ("outflow", outflow_series)]:
        details, metrics = walk_forward_backtest(
            series,
            timestamps_end=timestamps_end,
            horizon=min(horizon_steps, max(1, len(series) - min_train_size - 1)),
            min_train_size=min_train_size,
            forecaster=forecaster,
        )

        if metrics is None:
            summary[name] = {"mae": None, "rmse": None, "mape_excluding_gt_zero": None}
        else:
            summary[name] = {
                "mae": metrics.mae,
                "rmse": metrics.rmse,
                "mape_excluding_gt_zero": metrics.mape_excluding_gt_zero,
            }

        details_path = (eval_dir / f"forecast_ml_eval_details_{name}_{video_id}.csv").resolve()
        _write_csv(
            details_path,
            [
                {"origin_index": d["origin_index"], "horizon_step": d["horizon_step"], "y_true": d["y_true"], "y_pred": d["y_pred"], "abs_error": d["abs_error"]}
                for d in details
            ],
            ["origin_index", "horizon_step", "y_true", "y_pred", "abs_error"],
        )

    summary_path = (eval_dir / f"forecast_ml_eval_summary_{video_id}.json").resolve()
    _write_json(
        summary_path,
        {
            "video_id": video_id,
            "model": "ridge_regression",
            "lags": args.lags,
            "alpha": args.alpha,
            "forecast_bin_seconds": bin_seconds,
            "forecast_horizon_minutes": cfg.forecast_horizon_minutes,
            "min_train_size_bins": min_train_size,
            "n_bins": len(binned_rows),
            "metrics": summary,
            "artefacts": {
                "forecast_ml_csv": str(forecast_path),
                "eval_summary_json": str(summary_path),
            },
        },
    )

    info(
        "ml_forecast_done",
        video_id=video_id,
        lags=args.lags,
        alpha=args.alpha,
        forecast_ml_csv=str(forecast_path),
        forecast_ml_eval_summary_json=str(summary_path),
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
