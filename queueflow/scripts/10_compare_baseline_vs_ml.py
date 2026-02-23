from __future__ import annotations

import argparse
import csv
import json
import sys
from pathlib import Path

# Allow running from repo root
sys.path.append(str(Path(__file__).resolve().parents[1] / "src"))

from timeseries.backtesting import walk_forward_backtest
from timeseries.baselines import forecast_series
from timeseries.binning import bin_metrics_rows
from timeseries.features import make_lag_features, recursive_forecast_last_window
from timeseries.model_ridge import RidgeRegressor
from utils.config import load_config
from utils.logging import info, setup_logging, warn


def _repo_relative_path(path: Path) -> str:
    repo_root = Path(__file__).resolve().parents[1]
    try:
        return path.resolve().relative_to(repo_root).as_posix()
    except Exception:
        return str(path)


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

    parser = argparse.ArgumentParser(description="QueueFlow P5.3: compare baseline vs ML backtesting")
    parser.add_argument("--config", required=True)
    parser.add_argument("--baseline", default="exp_smoothing", help="ma|exp_smoothing")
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
        warn("compare_no_data", video_id=video_id, metrics_path=str(metrics_path))
        return 2

    timestamps_end = [float(r["timestamp_end"]) for r in binned_rows]
    horizon_steps = int((cfg.forecast_horizon_minutes * 60) // int(cfg.forecast_bin_seconds))

    def baseline_forecaster(train: list[float], horizon: int) -> list[float]:
        return forecast_series(
            train,
            method=args.baseline,
            horizon=horizon,
            ma_window=cfg.forecast_ma_window,
            exp_alpha=cfg.forecast_exp_alpha,
        )

    def ml_forecaster(train: list[float], horizon: int) -> list[float]:
        return _ridge_forecaster(train, lags=args.lags, alpha=args.alpha, horizon=horizon)

    targets = {
        "occupancy": [float(r["occupancy"]) for r in binned_rows],
        "inflow": [float(r["inflow"]) for r in binned_rows],
        "outflow": [float(r["outflow"]) for r in binned_rows],
    }

    results: dict[str, dict[str, dict[str, float | None]]] = {}

    for name, series in targets.items():
        # Use same horizon as Phase 4, but clamp so backtesting can run.
        min_train_baseline = max(3, int(cfg.forecast_ma_window))
        _, base_metrics = walk_forward_backtest(
            series,
            timestamps_end=timestamps_end,
            horizon=min(horizon_steps, max(1, len(series) - min_train_baseline - 1)),
            min_train_size=min_train_baseline,
            forecaster=baseline_forecaster,
        )

        min_train_ml = max(args.lags + 1, 6)
        _, ml_metrics = walk_forward_backtest(
            series,
            timestamps_end=timestamps_end,
            horizon=min(horizon_steps, max(1, len(series) - min_train_ml - 1)),
            min_train_size=min_train_ml,
            forecaster=ml_forecaster,
        )

        results[name] = {
            "baseline": {
                "mae": None if base_metrics is None else base_metrics.mae,
                "rmse": None if base_metrics is None else base_metrics.rmse,
                "mape_excluding_gt_zero": None if base_metrics is None else base_metrics.mape_excluding_gt_zero,
            },
            "ml_ridge": {
                "mae": None if ml_metrics is None else ml_metrics.mae,
                "rmse": None if ml_metrics is None else ml_metrics.rmse,
                "mape_excluding_gt_zero": None if ml_metrics is None else ml_metrics.mape_excluding_gt_zero,
            },
        }

    out_path = (cfg.output_dir / "eval" / f"forecast_compare_{video_id}.json").resolve()
    _write_json(
        out_path,
        {
            "video_id": video_id,
            "forecast_bin_seconds": cfg.forecast_bin_seconds,
            "forecast_horizon_minutes": cfg.forecast_horizon_minutes,
            "n_bins": len(binned_rows),
            "baseline_method": args.baseline,
            "ml_model": "ridge_regression",
            "ml_lags": args.lags,
            "ml_alpha": args.alpha,
            "metrics": results,
            "artefacts": {"compare_json": _repo_relative_path(out_path)},
        },
    )

    info("forecast_compare_done", video_id=video_id, compare_json=str(out_path))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
