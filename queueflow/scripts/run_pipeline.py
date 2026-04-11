from __future__ import annotations

"""QueueFlow CLI orchestrator for vision -> forecast -> recommend -> report.

Report linkage:
- Chapter 3.5 / 4.4: staged backend execution
- Chapter 4.6: forecast output generation and summary
- Chapter 4.7: module-level code organization

Reference linkage used in report:
- [1] Python standard library docs
"""

import argparse
import csv
import importlib.util
import json
import os
import statistics
import subprocess
import sys
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parents[1]
APP_CORE_PATH = REPO_ROOT / "src." / "2.app_core.py"
APP_CORE_SPEC = importlib.util.spec_from_file_location("queueflow_numbered_app_core", APP_CORE_PATH)
if APP_CORE_SPEC is None or APP_CORE_SPEC.loader is None:
    raise ImportError(f"Could not load app_core module from {APP_CORE_PATH}")
APP_CORE_MODULE = importlib.util.module_from_spec(APP_CORE_SPEC)
sys.modules[APP_CORE_SPEC.name] = APP_CORE_MODULE
APP_CORE_SPEC.loader.exec_module(APP_CORE_MODULE)

format_latency_one_liner = APP_CORE_MODULE.format_latency_one_liner
info = APP_CORE_MODULE.info
load_config = APP_CORE_MODULE.load_config
setup_logging = APP_CORE_MODULE.setup_logging
try_read_latency_profile = APP_CORE_MODULE.try_read_latency_profile
warn = APP_CORE_MODULE.warn


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    # Keep CLI options minimal and explicit for reproducible project demos.
    parser = argparse.ArgumentParser(description="QueueFlow end-to-end pipeline + report")
    parser.add_argument(
        "--config",
        action="append",
        help="Config YAML path (repeatable). If omitted, runs all configs/*.yaml.",
    )
    parser.add_argument(
        "--report-only",
        action="store_true",
        help="Generate the markdown report only; skip vision/forecast/recommend.",
    )
    parser.add_argument(
        "--metrics-input-path",
        default=None,
        help="Optional override metrics CSV path for report generation.",
    )
    parser.add_argument(
        "--metrics-source",
        default=None,
        help="Optional report label for the metrics source, e.g. 'solutions' or 'vision'.",
    )
    return parser.parse_args(argv)


def _resolve_configs(repo_root: Path, raw_configs: list[str] | None) -> list[Path]:
    # Default behavior: run all configs under configs/*.yaml when user does not
    # provide explicit --config values.
    if raw_configs:
        return [Path(c) for c in raw_configs]

    configs = sorted((repo_root / "configs").glob("*.yaml"))
    if configs:
        return configs

    print("[QueueFlow] No configs found under configs/*.yaml", file=sys.stderr)
    raise SystemExit(2)


def _pipeline_steps() -> list[tuple[str, list[str]]]:
    # Canonical step order from methodology: vision, forecast, recommend.
    return [
        ("vision", [sys.executable, str(APP_CORE_PATH), "pipeline", "vision"]),
        ("forecast", [sys.executable, str(APP_CORE_PATH), "pipeline", "forecast"]),
        ("recommend", [sys.executable, str(APP_CORE_PATH), "pipeline", "recommend"]),
    ]


def _repo_relative_path(path: Path) -> str:
    try:
        return path.resolve().relative_to(REPO_ROOT).as_posix()
    except Exception:
        return str(path)


def _read_csv_rows(path: Path) -> list[dict[str, str]]:
    with path.open("r", encoding="utf-8", newline="") as handle:
        return list(csv.DictReader(handle))


def _maybe_read_json(path: Path) -> dict | None:
    if not path.exists():
        return None
    return json.loads(path.read_text(encoding="utf-8"))


def _find_latest(root: Path, pattern: str) -> Path | None:
    if not root.exists():
        return None
    candidates = list(root.glob(pattern))
    if not candidates:
        return None
    candidates.sort(key=lambda path: path.stat().st_mtime, reverse=True)
    return candidates[0]


def _mot17_eval_root() -> Path:
    override = os.environ.get("QUEUEFLOW_MOT17_EVAL_ROOT")
    if override:
        return Path(override).expanduser().resolve()
    return (REPO_ROOT / "data" / "processed" / "mot17_eval").resolve()


def _find_latest_mot17_eval_summary() -> Path | None:
    return _find_latest(_mot17_eval_root(), "**/eval_summary_*.json")


def _mot17_full_eval_root() -> Path:
    override = os.environ.get("QUEUEFLOW_MOT17_FULL_EVAL_ROOT")
    if override:
        return Path(override).expanduser().resolve()
    return (REPO_ROOT / "data" / "processed" / "mot17_full_eval").resolve()


def _find_latest_mot17_full_eval_summary() -> Path | None:
    return _find_latest(_mot17_full_eval_root(), "**/eval_summary_queue.json")


def _extract_eval_metric_block(payload: dict) -> tuple[str, str, float | None, float | None, float | None, float | None]:
    seq = str(payload.get("sequence", "N/A"))
    bin_seconds = payload.get("bin_seconds")
    bin_s = str(int(bin_seconds)) if isinstance(bin_seconds, (int, float)) else "N/A"

    occ_mae = occ_mape = inflow_mae = outflow_mae = None
    metrics = payload.get("metrics")
    if isinstance(metrics, dict):
        occ = metrics.get("occupancy")
        if isinstance(occ, dict):
            occ_mae = occ.get("mae")
            occ_mape = occ.get("mape_excluding_gt_zero")
        inflow = metrics.get("inflow")
        if isinstance(inflow, dict):
            inflow_mae = inflow.get("mae")
        outflow = metrics.get("outflow")
        if isinstance(outflow, dict):
            outflow_mae = outflow.get("mae")

    return seq, bin_s, occ_mae, occ_mape, inflow_mae, outflow_mae


def _render_eval_appendix_lines(*, heading: str, path: Path, payload: dict, notes: str) -> list[str]:
    seq, bin_s, occ_mae, occ_mape, inflow_mae, outflow_mae = _extract_eval_metric_block(payload)
    return [
        f"## {heading}\n",
        f"- sequence: `{seq}`",
        f"- bin_seconds: `{bin_s}`",
        f"- occupancy MAE/MAPE: {_fmt(occ_mae)} / {_fmt(occ_mape)}",
        f"- inflow/outflow MAE: {_fmt(inflow_mae)} / {_fmt(outflow_mae)}",
        f"- notes: {notes}\n",
        f"Artifacts: `{_repo_relative_path(path)}`\n",
    ]


def _render_mot17_full_appendix_lines() -> list[str]:
    path = _find_latest_mot17_full_eval_summary()
    if path is None:
        return [
            "## MOT17 Full Images Evaluation (YOLO+Track)\n",
            "- MOT17 full-images eval not available (run archive/mot17/scripts/19_download_mot17_full.py + archive/mot17/scripts/20_run_ultralytics_on_mot17.py + archive/mot17/scripts/22_eval_mot17_full_queue_metrics.py)\n",
        ]

    try:
        payload = json.loads(path.read_text(encoding="utf-8"))
        if not isinstance(payload, dict):
            raise ValueError("eval summary json is not an object")
    except Exception as exc:
        return [
            "## MOT17 Full Images Evaluation (YOLO+Track)\n",
            f"- MOT17 full-images eval: error reading eval summary: `{_repo_relative_path(path)}` ({exc})\n",
        ]

    trackeval_path = (path.parent / "trackeval_summary.json").resolve()
    trackeval_note = None
    if trackeval_path.exists():
        try:
            payload = json.loads(trackeval_path.read_text(encoding="utf-8"))
            if isinstance(payload, dict):
                hota = payload.get("HOTA") or payload.get("hota")
                mota = payload.get("MOTA") or payload.get("mota")
                idf1 = payload.get("IDF1") or payload.get("idf1")
                if any(isinstance(value, (int, float)) for value in (hota, mota, idf1)):
                    trackeval_note = (
                        "- TrackEval (if available): "
                        f"HOTA={_fmt(hota) if isinstance(hota, (int, float)) else 'N/A'}, "
                        f"MOTA={_fmt(mota) if isinstance(mota, (int, float)) else 'N/A'}, "
                        f"IDF1={_fmt(idf1) if isinstance(idf1, (int, float)) else 'N/A'}"
                    )
        except Exception:
            trackeval_note = f"- TrackEval: error reading `{_repo_relative_path(trackeval_path)}`"

    lines = _render_eval_appendix_lines(
        heading="MOT17 Full Images Evaluation (YOLO+Track)",
        path=path,
        payload=payload,
        notes="full-images evaluation (Ultralytics YOLO+tracker on img1; no manual labels)",
    )
    if trackeval_note is not None:
        lines.insert(-2, trackeval_note)
        lines.insert(-2, f"  - trackeval_json: `{_repo_relative_path(trackeval_path)}`")
    return lines


def _render_mot17_appendix_lines() -> list[str]:
    path = _find_latest_mot17_eval_summary()
    if path is None:
        return [
            "## MOT17 Labels-Only Evaluation (Appendix)\n",
            "- MOT17 eval not available (run archive/mot17/scripts/13_download_mot17_labels.py + archive/mot17/scripts/17_eval_mot17_labels.py)\n",
        ]

    try:
        payload = json.loads(path.read_text(encoding="utf-8"))
        if not isinstance(payload, dict):
            raise ValueError("eval summary json is not an object")
    except Exception as exc:
        return [
            "## MOT17 Labels-Only Evaluation (Appendix)\n",
            f"- MOT17 eval: error reading eval summary: `{_repo_relative_path(path)}` ({exc})\n",
        ]

    return _render_eval_appendix_lines(
        heading="MOT17 Labels-Only Evaluation (Appendix)",
        path=path,
        payload=payload,
        notes="labels-only evaluation (det.txt + IoU tracker; no images)",
    )


def _find_latest_gate_json(eval_dir: Path, video_id: str) -> Path | None:
    return _find_latest(eval_dir, f"detector_gate_comparison_{video_id}*.json")


def _find_latest_qc_json(qc_dir: Path, video_id: str) -> Path | None:
    return _find_latest(qc_dir, f"video_qc_{video_id}*.json")


def _find_latest_latency_json(eval_dir: Path, video_id: str) -> Path | None:
    return _find_latest(eval_dir, f"latency_profile_{video_id}*.json")


def _boolish(value: object) -> str:
    if isinstance(value, bool):
        return "true" if value else "false"
    return "N/A"


def _summarize_qc_one_liner(qc: dict) -> str:
    meta = qc.get("video_metadata")
    flags = qc.get("qc_flags")
    rec = qc.get("recommended_settings")

    duration_s = None
    fps = None
    resolution_str = None
    if isinstance(meta, dict):
        duration_s = meta.get("duration_seconds")
        fps = meta.get("fps")
        resolution = meta.get("resolution")
        if isinstance(resolution, dict):
            width = resolution.get("width")
            height = resolution.get("height")
            if isinstance(width, (int, float)) and isinstance(height, (int, float)):
                resolution_str = f"{int(width)}x{int(height)}"

    very_short = too_short = shaky = None
    if isinstance(flags, dict):
        very_short = flags.get("very_short")
        too_short = flags.get("too_short")
        shaky = flags.get("shaky")

    rec_window = rec_bin = None
    if isinstance(rec, dict):
        rec_window = rec.get("recommended_window_seconds")
        rec_bin = rec.get("recommended_forecast_bin_seconds")

    parts: list[str] = []
    parts.append(f"duration={float(duration_s):.2f}s" if isinstance(duration_s, (int, float)) else "duration=N/A")
    parts.append(f"fps={float(fps):.2f}" if isinstance(fps, (int, float)) else "fps=N/A")
    parts.append(f"res={resolution_str or 'N/A'}")
    parts.append(
        "flags(" + ", ".join(
            [
                f"very_short={_boolish(very_short)}",
                f"too_short={_boolish(too_short)}",
                f"shaky={_boolish(shaky)}",
            ]
        ) + ")"
    )

    rec_parts: list[str] = []
    if isinstance(rec_window, (int, float)):
        rec_parts.append(f"window={float(rec_window)}")
    if isinstance(rec_bin, (int, float)):
        rec_parts.append(f"bin={int(rec_bin)}")
    if rec_parts:
        parts.append("rec(" + ", ".join(rec_parts) + ")")

    return "QC: " + " ".join(parts)


def _summarize_gate(gate: dict) -> list[str]:
    lines: list[str] = []

    baseline = None
    comparison = gate.get("comparison_vs_first")
    if isinstance(comparison, dict):
        baseline = comparison.get("baseline_label")

    weights = gate.get("weights")
    if isinstance(weights, list):
        labels = [str(weight.get("label")) for weight in weights if isinstance(weight, dict) and "label" in weight]
        if labels:
            lines.append(f"- gate weights compared: {', '.join(labels)}")

    if baseline is not None:
        lines.append(f"- gate baseline label: {baseline}")

    metrics_by_weight = gate.get("metrics_by_weight")
    if isinstance(metrics_by_weight, dict) and baseline in metrics_by_weight:
        baseline_metrics = metrics_by_weight.get(baseline)
        if isinstance(baseline_metrics, dict):
            lines.append(
                f"- gate baseline MAE/MAPE: {_fmt(baseline_metrics.get('mae'))} / {_fmt(baseline_metrics.get('mape_excluding_gt_zero'))}"
            )

    best_label = None
    best_mae = None
    if isinstance(metrics_by_weight, dict):
        for label, metrics in metrics_by_weight.items():
            if not isinstance(metrics, dict):
                continue
            mae = metrics.get("mae")
            if isinstance(mae, (int, float)) and (best_mae is None or float(mae) < best_mae):
                best_mae = float(mae)
                best_label = str(label)
    if best_label is not None and best_mae is not None:
        lines.append(f"- gate best (min MAE): {best_label} (MAE={best_mae:.4f})")

    runtime = gate.get("runtime")
    if isinstance(runtime, dict):
        images = runtime.get("images")
        if isinstance(images, int):
            lines.append(f"- gate labeled frames: {images}")

    return lines


def _fmt(value: float | None) -> str:
    if value is None:
        return "N/A"
    return f"{value:.4f}" if isinstance(value, float) else str(value)


def _resolve_metrics_csv(cfg, video_id: str, metrics_input_path: str | None) -> Path:
    metrics_csv = Path(metrics_input_path).resolve() if metrics_input_path is not None else (cfg.output_dir / f"metrics_{video_id}.csv").resolve()
    if metrics_input_path is None and not metrics_csv.exists():
        alternative = (cfg.output_dir / f"metrics_solutions_{video_id}.csv").resolve()
        if alternative.exists():
            return alternative
    return metrics_csv


def _resolve_metrics_source(metrics_csv: Path, metrics_source: str | None) -> str:
    if metrics_source is not None:
        return metrics_source
    return "solutions" if "metrics_solutions_" in metrics_csv.name else "vision"


def _forecast_summary_lines(forecast_csv: Path) -> list[str]:
    lines = ["## Forecast Summary (2h baseline)\n"]
    forecast_rows = _read_csv_rows(forecast_csv)
    lines.append(f"- horizon rows: {len(forecast_rows)}")
    if forecast_rows:
        first = forecast_rows[0]
        last = forecast_rows[-1]
        lines.append(
            f"- first bin occupancy_pred: {_fmt(float(first.get('occupancy_pred', 0.0)))} (t_end={_fmt(float(first.get('timestamp_end', 0.0)))})"
        )
        lines.append(
            f"- last bin occupancy_pred: {_fmt(float(last.get('occupancy_pred', 0.0)))} (t_end={_fmt(float(last.get('timestamp_end', 0.0)))})\n"
        )
    lines.append(f"Artifacts: `{_repo_relative_path(forecast_csv)}`\n")
    return lines


def _write_report_for_config(config_path: Path, *, metrics_input_path: str | None = None, metrics_source: str | None = None) -> int:
    cfg = load_config(config_path)
    video_id = cfg.input_video_path.stem

    metrics_csv = _resolve_metrics_csv(cfg, video_id, metrics_input_path)
    forecast_csv = (cfg.output_dir / f"forecast_{video_id}.csv").resolve()
    rec_json = (cfg.output_dir / f"recommendations_{video_id}.json").resolve()
    vision_eval_summary = (cfg.output_dir / "eval" / f"vision_eval_summary_{video_id}.json").resolve()
    forecast_eval_summary = (cfg.output_dir / "eval" / f"forecast_eval_summary_{video_id}.json").resolve()

    if not metrics_csv.exists():
        raise SystemExit(f"metrics CSV not found: {metrics_csv}")

    metrics_rows = _read_csv_rows(metrics_csv)
    occupancies = [float(row.get("occupancy", 0.0)) for row in metrics_rows]
    inflows = [float(row.get("inflow", 0.0)) for row in metrics_rows]
    outflows = [float(row.get("outflow", 0.0)) for row in metrics_rows]
    stagnations = [float(row.get("stagnation_ratio", 0.0)) for row in metrics_rows]

    vision_eval = _maybe_read_json(vision_eval_summary)
    forecast_eval = _maybe_read_json(forecast_eval_summary)
    recs = _maybe_read_json(rec_json)

    lines: list[str] = [f"# QueueFlow Report — {video_id}\n"]
    lines.append("## Inputs\n")
    lines.append(f"- config: `{_repo_relative_path(config_path)}`")
    lines.append(f"- video: `{_repo_relative_path(cfg.input_video_path)}`\n")
    lines.append(f"- detector_weights_path: `{cfg.detector_weights_path}`\n")

    resolved_metrics_source = _resolve_metrics_source(metrics_csv, metrics_source)
    lines.append(f"- metrics_source: `{resolved_metrics_source}`")
    lines.append(f"- metrics_csv: `{_repo_relative_path(metrics_csv)}`\n")

    qc_json_path = _find_latest_qc_json((cfg.output_dir / "qc").resolve(), video_id)
    if qc_json_path is None:
        lines.append("- QC: not available (use the UI preview/QC step or the internal QC helper)\n")
    else:
        try:
            qc = _maybe_read_json(qc_json_path)
            if qc and isinstance(qc, dict):
                lines.append(f"- {_summarize_qc_one_liner(qc)}")
                lines.append(f"  - qc_json: `{_repo_relative_path(qc_json_path)}`\n")
            else:
                lines.append(f"- QC: error reading qc json (empty or invalid): `{_repo_relative_path(qc_json_path)}`\n")
        except Exception:
            lines.append(f"- QC: error reading qc json: `{_repo_relative_path(qc_json_path)}`\n")

    eval_dir = (cfg.output_dir / "eval").resolve()
    latency_json_path = _find_latest_latency_json(eval_dir, video_id)
    if latency_json_path is None:
        lines.append("- latency: not available (run scripts/25_profile_latency.py)\n")
    else:
        try:
            payload = try_read_latency_profile(latency_json_path)
            if payload and isinstance(payload, dict):
                lines.append(format_latency_one_liner(payload))
                lines.append(f"  - latency_json: `{_repo_relative_path(latency_json_path)}`\n")
            else:
                lines.append(f"- latency: error reading latency json (empty or invalid): `{_repo_relative_path(latency_json_path)}`\n")
        except Exception as exc:
            lines.append(f"- latency: error reading latency json: `{_repo_relative_path(latency_json_path)}` ({exc})\n")

    lines.append("## Metrics Summary\n")
    lines.append(f"- windows: {len(metrics_rows)}")
    lines.append(f"- occupancy mean/max: {_fmt(statistics.mean(occupancies) if occupancies else None)} / {_fmt(max(occupancies) if occupancies else None)}")
    lines.append(f"- inflow total: {_fmt(sum(inflows) if inflows else None)}")
    lines.append(f"- outflow total: {_fmt(sum(outflows) if outflows else None)}")
    lines.append(
        f"- stagnation_ratio mean/max: {_fmt(statistics.mean(stagnations) if stagnations else None)} / {_fmt(max(stagnations) if stagnations else None)}\n"
    )
    lines.append(f"Artifacts: `{_repo_relative_path(metrics_csv)}`\n")

    if forecast_csv.exists():
        lines.extend(_forecast_summary_lines(forecast_csv))
    else:
        warn("report_missing_forecast", video_id=video_id, forecast_csv=str(forecast_csv))

    lines.append("## Recommendations\n")
    if recs and isinstance(recs.get("events"), list):
        lines.append(f"- events: {len(recs['events'])}\n")
    else:
        lines.append("- events: N/A (no recommendations json)\n")
    if rec_json.exists():
        lines.append(f"Artifacts: `{_repo_relative_path(rec_json)}`\n")

    lines.append("## Evaluation\n")
    if vision_eval and isinstance(vision_eval.get("metrics"), dict):
        metrics = vision_eval["metrics"]
        lines.append(f"- vision occupancy MAE: {_fmt(metrics.get('mae'))}")
        lines.append(f"- vision occupancy RMSE: {_fmt(metrics.get('rmse'))}")
        lines.append(f"- vision occupancy MAPE (excluding gt=0): {_fmt(metrics.get('mape_excluding_gt_zero'))}\n")
    else:
        lines.append("- vision eval: not available\n")

    if forecast_eval and isinstance(forecast_eval.get("metrics"), dict):
        lines.append("- forecast eval: see forecast_eval_summary JSON (may be null if series too short)\n")
    else:
        lines.append("- forecast eval: not available\n")

    lines.extend(_render_mot17_appendix_lines())
    lines.extend(_render_mot17_full_appendix_lines())

    gate_json_path = _find_latest_gate_json(eval_dir, video_id)
    if gate_json_path is not None:
        gate = _maybe_read_json(gate_json_path)
        if gate and isinstance(gate, dict):
            lines.append("### Detector KPI Gate\n")
            lines.append(f"Artifacts: `{_repo_relative_path(gate_json_path)}`\n")
            lines.extend(_summarize_gate(gate))
            lines.append("")

    output_path = (cfg.output_dir / f"report_{video_id}.md").resolve()
    output_path.parent.mkdir(parents=True, exist_ok=True)
    output_path.write_text("\n".join(lines) + "\n", encoding="utf-8")

    info("report_done", video_id=video_id, report_md=str(output_path))
    return 0


def _run_steps_for_config(
    repo_root: Path,
    cfg_path: Path,
    steps: list[tuple[str, list[str]]],
    *,
    metrics_input_path: str | None,
    metrics_source: str | None,
) -> int:
    print(f"[QueueFlow] Running pipeline for config: {cfg_path}")

    for step_name, base_cmd in steps:
        proc = subprocess.run([*base_cmd, "--config", str(cfg_path)], cwd=str(repo_root))
        if proc.returncode == 0:
            continue

        print(f"[QueueFlow] run_all failed at step={step_name}", file=sys.stderr)
        return proc.returncode

    try:
        return _write_report_for_config(
            cfg_path,
            metrics_input_path=metrics_input_path,
            metrics_source=metrics_source,
        )
    except SystemExit as exc:
        code = exc.code if isinstance(exc.code, int) else 1
        return code


def main(argv: list[str] | None = None) -> int:
    setup_logging()

    args = parse_args(argv)
    configs = _resolve_configs(REPO_ROOT, args.config)
    steps = _pipeline_steps()

    for cfg in configs:
        cfg_path = cfg if cfg.is_absolute() else (REPO_ROOT / cfg)
        if not cfg_path.exists():
            print(f"[QueueFlow] Config not found: {cfg_path}", file=sys.stderr)
            return 2

        if args.report_only:
            try:
                exit_code = _write_report_for_config(
                    cfg_path,
                    metrics_input_path=args.metrics_input_path,
                    metrics_source=args.metrics_source,
                )
            except SystemExit as exc:
                return exc.code if isinstance(exc.code, int) else 1
        else:
            exit_code = _run_steps_for_config(
                REPO_ROOT,
                cfg_path,
                steps,
                metrics_input_path=args.metrics_input_path,
                metrics_source=args.metrics_source,
            )
        if exit_code != 0:
            return exit_code

    return 0


if __name__ == "__main__":
    raise SystemExit(main())
