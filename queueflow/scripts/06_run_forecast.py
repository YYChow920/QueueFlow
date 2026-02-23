from __future__ import annotations

import argparse
import csv
import sys
from pathlib import Path

import json

# Allow running from repo root
sys.path.append(str(Path(__file__).resolve().parents[1] / "src"))

from timeseries.baselines import forecast_series
from timeseries.binning import bin_metrics_rows
from timeseries.backtesting import walk_forward_backtest
from forecast.queue_projection import project_queue
from forecast.rate_estimator import estimate_rates_from_windows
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


def _binned_metrics_path(output_dir: Path, video_id: str, metrics_path: Path) -> Path:
    if "metrics_solutions_" in metrics_path.name:
        return (output_dir / f"binned_metrics_solutions_{video_id}.csv").resolve()
    return (output_dir / f"binned_metrics_{video_id}.csv").resolve()


def main() -> int:
    setup_logging()

    parser = argparse.ArgumentParser(description="QueueFlow Phase 4: baseline forecasting")
    parser.add_argument("--config", required=True, help="Path to YAML config")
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
    if not metrics_path.exists():
        raise SystemExit(f"metrics CSV not found: {metrics_path}")

    metrics_rows = _read_metrics_csv(metrics_path)

    # --- Projection mode (mobile/low-data) ---
    if getattr(cfg, "forecast_mode", "baseline") == "projection":
        if not metrics_rows:
            warn("forecast_no_data", video_id=video_id, metrics_path=str(metrics_path))
            return 2

        step_seconds = int(cfg.projection_step_seconds)
        binned_rows = bin_metrics_rows(metrics_rows, bin_seconds=step_seconds)
        binned_path = _binned_metrics_path(cfg.output_dir, video_id, metrics_path)
        _write_csv(
            binned_path,
            binned_rows,
            [
                "timestamp_start",
                "timestamp_end",
                "occupancy",
                "inflow",
                "outflow",
                "avg_speed",
                "stagnation_ratio",
            ],
        )

        n0 = float(metrics_rows[-1].get("occupancy", 0.0))
        rate = estimate_rates_from_windows(
            metrics_rows,
            window_seconds=int(cfg.window_seconds),
            lookback_seconds=int(cfg.rate_estimation_window_seconds),
        )

        horizon_seconds = int(cfg.forecast_horizon_minutes) * 60
        steps = int(horizon_seconds // step_seconds)
        if steps <= 0:
            raise SystemExit("forecast_horizon_minutes too small for projection_step_seconds")

        base_rows = project_queue(
            n0=n0,
            lambda_in_per_s=rate.lambda_in_per_s,
            mu_out_per_s=rate.mu_out_per_s,
            horizon_seconds=horizon_seconds,
            step_seconds=step_seconds,
        )
        busy_rows = project_queue(
            n0=n0,
            lambda_in_per_s=rate.lambda_in_per_s * float(cfg.scenario_busy_lambda_multiplier),
            mu_out_per_s=rate.mu_out_per_s,
            horizon_seconds=horizon_seconds,
            step_seconds=step_seconds,
        )
        relief_rows = project_queue(
            n0=n0,
            lambda_in_per_s=rate.lambda_in_per_s,
            mu_out_per_s=rate.mu_out_per_s * float(cfg.scenario_relief_mu_multiplier),
            horizon_seconds=horizon_seconds,
            step_seconds=step_seconds,
        )

        last_t_end = float(metrics_rows[-1].get("timestamp_end", 0.0))
        forecast_rows: list[dict[str, float]] = []
        for i in range(steps):
            b = base_rows[i]
            busy = busy_rows[i]
            relief = relief_rows[i]
            forecast_rows.append(
                {
                    "horizon_step": float(i + 1),
                    "timestamp_start": float(last_t_end + b["timestamp_start"]),
                    "timestamp_end": float(last_t_end + b["timestamp_end"]),
                    # Base scenario (preserve existing columns)
                    "occupancy_pred": float(b["occupancy_pred"]),
                    "inflow_pred": float(rate.lambda_in_per_s * step_seconds),
                    "outflow_pred": float(rate.mu_out_per_s * step_seconds),
                    # Extra scenario columns
                    "occupancy_pred_busy": float(busy["occupancy_pred"]),
                    "occupancy_pred_relief": float(relief["occupancy_pred"]),
                }
            )

        forecast_path = (cfg.output_dir / f"forecast_{video_id}.csv").resolve()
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
                "occupancy_pred_busy",
                "occupancy_pred_relief",
            ],
        )

        info(
            "forecast_done",
            video_id=video_id,
            method="projection",
            bin_seconds=step_seconds,
            horizon_steps=steps,
            binned_metrics_csv=str(binned_path),
            forecast_csv=str(forecast_path),
            forecast_eval_summary_json=None,
        )
        return 0

    # --- Baseline mode (existing time-series binning + baselines) ---
    binned_rows = bin_metrics_rows(metrics_rows, bin_seconds=cfg.forecast_bin_seconds)

    binned_path = _binned_metrics_path(cfg.output_dir, video_id, metrics_path)
    _write_csv(
        binned_path,
        binned_rows,
        [
            "timestamp_start",
            "timestamp_end",
            "occupancy",
            "inflow",
            "outflow",
            "avg_speed",
            "stagnation_ratio",
        ],
    )

    if not binned_rows:
        warn("forecast_no_data", video_id=video_id, metrics_path=str(metrics_path))
        return 2

    bin_seconds = int(cfg.forecast_bin_seconds)
    horizon_steps = int((cfg.forecast_horizon_minutes * 60) // bin_seconds)
    if horizon_steps <= 0:
        raise SystemExit("forecast_horizon_minutes too small for forecast_bin_seconds")

    occupancy_series = [float(r["occupancy"]) for r in binned_rows]
    inflow_series = [float(r["inflow"]) for r in binned_rows]
    outflow_series = [float(r["outflow"]) for r in binned_rows]

    occ_pred = forecast_series(
        occupancy_series,
        method=cfg.forecast_method,
        horizon=horizon_steps,
        ma_window=cfg.forecast_ma_window,
        exp_alpha=cfg.forecast_exp_alpha,
    )
    inflow_pred = forecast_series(
        inflow_series,
        method=cfg.forecast_method,
        horizon=horizon_steps,
        ma_window=cfg.forecast_ma_window,
        exp_alpha=cfg.forecast_exp_alpha,
    )
    outflow_pred = forecast_series(
        outflow_series,
        method=cfg.forecast_method,
        horizon=horizon_steps,
        ma_window=cfg.forecast_ma_window,
        exp_alpha=cfg.forecast_exp_alpha,
    )

    last_bin_end = float(binned_rows[-1]["timestamp_end"])
    forecast_rows: list[dict[str, float]] = []
    for h in range(1, horizon_steps + 1):
        start = last_bin_end + (h - 1) * bin_seconds
        end = last_bin_end + h * bin_seconds
        forecast_rows.append(
            {
                "horizon_step": float(h),
                "timestamp_start": float(start),
                "timestamp_end": float(end),
                "occupancy_pred": float(occ_pred[h - 1]),
                "inflow_pred": float(inflow_pred[h - 1]),
                "outflow_pred": float(outflow_pred[h - 1]),
            }
        )

    forecast_path = (cfg.output_dir / f"forecast_{video_id}.csv").resolve()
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

    # --- Walk-forward backtesting (Phase 4.3) ---
    eval_dir = (cfg.output_dir / "eval").resolve()
    timestamps_end = [float(r["timestamp_end"]) for r in binned_rows]
    min_train_size = max(3, int(cfg.forecast_ma_window))

    def _make_forecaster(method: str, ma_window: int, exp_alpha: float):
        def f(train: list[float], horizon: int) -> list[float]:
            return forecast_series(
                train,
                method=method,
                horizon=horizon,
                ma_window=ma_window,
                exp_alpha=exp_alpha,
            )

        return f

    forecaster = _make_forecaster(cfg.forecast_method, cfg.forecast_ma_window, cfg.forecast_exp_alpha)

    backtest_details: list[dict[str, object]] = []
    summary_metrics: dict[str, dict[str, float | None]] = {}
    for name, series in [
        ("occupancy", occupancy_series),
        ("inflow", inflow_series),
        ("outflow", outflow_series),
    ]:
        details, metrics = walk_forward_backtest(
            series,
            timestamps_end=timestamps_end,
            horizon=min(horizon_steps, max(1, len(series) - min_train_size - 1)),
            min_train_size=min_train_size,
            forecaster=forecaster,
        )

        for d in details:
            d["metric"] = name
        backtest_details.extend(details)

        if metrics is None:
            summary_metrics[name] = {"mae": None, "rmse": None, "mape_excluding_gt_zero": None}
        else:
            summary_metrics[name] = {
                "mae": metrics.mae,
                "rmse": metrics.rmse,
                "mape_excluding_gt_zero": metrics.mape_excluding_gt_zero,
            }

    details_path = (eval_dir / f"forecast_eval_details_{video_id}.csv").resolve()
    _write_csv(
        details_path,
        backtest_details,
        [
            "metric",
            "origin_index",
            "origin_time_end",
            "horizon_step",
            "target_index",
            "target_time_end",
            "y_true",
            "y_pred",
            "abs_error",
        ],
    )

    summary_path = (eval_dir / f"forecast_eval_summary_{video_id}.json").resolve()
    _write_json(
        summary_path,
        {
            "video_id": video_id,
            "method": cfg.forecast_method,
            "forecast_bin_seconds": bin_seconds,
            "forecast_horizon_minutes": cfg.forecast_horizon_minutes,
            "min_train_size_bins": min_train_size,
            "n_bins": len(binned_rows),
            "metrics": summary_metrics,
            "artefacts": {
                "binned_metrics_csv": _repo_relative_path(binned_path),
                "forecast_csv": _repo_relative_path(forecast_path),
                "eval_details_csv": _repo_relative_path(details_path),
                "eval_summary_json": _repo_relative_path(summary_path),
            },
        },
    )

    info(
        "forecast_done",
        video_id=video_id,
        method=cfg.forecast_method,
        bin_seconds=bin_seconds,
        horizon_steps=horizon_steps,
        binned_metrics_csv=str(binned_path),
        forecast_csv=str(forecast_path),
        forecast_eval_summary_json=str(summary_path),
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
