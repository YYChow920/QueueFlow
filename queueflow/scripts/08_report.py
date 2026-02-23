from __future__ import annotations

import argparse
import csv
import json
import os
import statistics
import sys
from pathlib import Path

# Allow running from repo root
sys.path.append(str(Path(__file__).resolve().parents[1] / "src"))

from utils.config import load_config
from utils.latency_profile import format_latency_one_liner, try_read_latency_profile
from utils.logging import info, setup_logging, warn


def _repo_relative_path(path: Path) -> str:
    repo_root = Path(__file__).resolve().parents[1]
    try:
        return path.resolve().relative_to(repo_root).as_posix()
    except Exception:
        return str(path)


def _read_csv_rows(path: Path) -> list[dict[str, str]]:
    with path.open("r", encoding="utf-8", newline="") as f:
        return list(csv.DictReader(f))


def _maybe_read_json(path: Path) -> dict | None:
    if not path.exists():
        return None
    return json.loads(path.read_text(encoding="utf-8"))


def _mot17_eval_root() -> Path:
    """Return the MOT17 labels-only eval root.

    Default location: <repo_root>/data/processed/mot17_eval

    For tests or custom setups, you can override with env:
      QUEUEFLOW_MOT17_EVAL_ROOT=/path/to/mot17_eval
    """
    repo_root = Path(__file__).resolve().parents[1]
    override = os.environ.get("QUEUEFLOW_MOT17_EVAL_ROOT")
    if override:
        return Path(override).expanduser().resolve()
    return (repo_root / "data" / "processed" / "mot17_eval").resolve()


def _find_latest_mot17_eval_summary() -> Path | None:
    root = _mot17_eval_root()
    if not root.exists():
        return None
    candidates = list(root.glob("**/eval_summary_*.json"))
    if not candidates:
        return None
    candidates.sort(key=lambda p: p.stat().st_mtime, reverse=True)
    return candidates[0]


def _mot17_full_eval_root() -> Path:
    """Return the MOT17 full-images eval root.

    Default location: <repo_root>/data/processed/mot17_full_eval

    For tests or custom setups, you can override with env:
      QUEUEFLOW_MOT17_FULL_EVAL_ROOT=/path/to/mot17_full_eval
    """
    repo_root = Path(__file__).resolve().parents[1]
    override = os.environ.get("QUEUEFLOW_MOT17_FULL_EVAL_ROOT")
    if override:
        return Path(override).expanduser().resolve()
    return (repo_root / "data" / "processed" / "mot17_full_eval").resolve()


def _find_latest_mot17_full_eval_summary() -> Path | None:
    root = _mot17_full_eval_root()
    if not root.exists():
        return None
    candidates = list(root.glob("**/eval_summary_queue.json"))
    if not candidates:
        return None
    candidates.sort(key=lambda p: p.stat().st_mtime, reverse=True)
    return candidates[0]


def _render_mot17_full_appendix_lines() -> list[str]:
    path = _find_latest_mot17_full_eval_summary()
    if path is None:
        return [
            "## MOT17 Full Images Evaluation (YOLO+Track)\n",
            "- MOT17 full-images eval not available (run scripts/19_download_mot17_full.py + scripts/20_run_ultralytics_on_mot17.py + scripts/22_eval_mot17_full_queue_metrics.py)\n",
        ]

    try:
        payload = json.loads(path.read_text(encoding="utf-8"))
        if not isinstance(payload, dict):
            raise ValueError("eval summary json is not an object")
    except Exception as e:
        return [
            "## MOT17 Full Images Evaluation (YOLO+Track)\n",
            f"- MOT17 full-images eval: error reading eval summary: `{_repo_relative_path(path)}` ({e})\n",
        ]

    seq = str(payload.get("sequence", "N/A"))
    bin_seconds = payload.get("bin_seconds")
    if isinstance(bin_seconds, (int, float)):
        bin_s = str(int(bin_seconds))
    else:
        bin_s = "N/A"

    metrics = payload.get("metrics")
    occ_mae = occ_mape = inflow_mae = outflow_mae = None
    if isinstance(metrics, dict):
        occ = metrics.get("occupancy")
        if isinstance(occ, dict):
            occ_mae = occ.get("mae")
            occ_mape = occ.get("mape_excluding_gt_zero")
        inf = metrics.get("inflow")
        if isinstance(inf, dict):
            inflow_mae = inf.get("mae")
        outf = metrics.get("outflow")
        if isinstance(outf, dict):
            outflow_mae = outf.get("mae")

    # Optional TrackEval summary in same folder.
    trackeval_path = (path.parent / "trackeval_summary.json").resolve()
    trackeval_note = None
    if trackeval_path.exists():
        try:
            te = json.loads(trackeval_path.read_text(encoding="utf-8"))
            if isinstance(te, dict):
                # Best-effort: show a compact hint if common keys exist.
                hota = te.get("HOTA") or te.get("hota")
                mota = te.get("MOTA") or te.get("mota")
                idf1 = te.get("IDF1") or te.get("idf1")
                if any(isinstance(v, (int, float)) for v in (hota, mota, idf1)):
                    trackeval_note = f"- TrackEval (if available): HOTA={_fmt(hota) if isinstance(hota, (int, float)) else 'N/A'}, MOTA={_fmt(mota) if isinstance(mota, (int, float)) else 'N/A'}, IDF1={_fmt(idf1) if isinstance(idf1, (int, float)) else 'N/A'}"
        except Exception:
            trackeval_note = f"- TrackEval: error reading `{_repo_relative_path(trackeval_path)}`"

    lines = [
        "## MOT17 Full Images Evaluation (YOLO+Track)\n",
        f"- sequence: `{seq}`",
        f"- bin_seconds: `{bin_s}`",
        f"- occupancy MAE/MAPE: {_fmt(occ_mae)} / {_fmt(occ_mape)}",
        f"- inflow/outflow MAE: {_fmt(inflow_mae)} / {_fmt(outflow_mae)}",
        "- notes: full-images evaluation (Ultralytics YOLO+tracker on img1; no manual labels)\n",
        f"Artifacts: `{_repo_relative_path(path)}`\n",
    ]
    if trackeval_note is not None:
        # Insert before artifacts line for readability.
        lines.insert(-2, trackeval_note)
        lines.insert(-2, f"  - trackeval_json: `{_repo_relative_path(trackeval_path)}`")
    return lines


def _render_mot17_appendix_lines() -> list[str]:
    path = _find_latest_mot17_eval_summary()
    if path is None:
        return [
            "## MOT17 Labels-Only Evaluation (Appendix)\n",
            "- MOT17 eval not available (run scripts/13_download_mot17_labels.py + scripts/17_eval_mot17_labels.py)\n",
        ]

    try:
        payload = json.loads(path.read_text(encoding="utf-8"))
        if not isinstance(payload, dict):
            raise ValueError("eval summary json is not an object")
    except Exception as e:
        return [
            "## MOT17 Labels-Only Evaluation (Appendix)\n",
            f"- MOT17 eval: error reading eval summary: `{_repo_relative_path(path)}` ({e})\n",
        ]

    seq = str(payload.get("sequence", "N/A"))
    bin_seconds = payload.get("bin_seconds")
    if isinstance(bin_seconds, (int, float)):
        bin_s = str(int(bin_seconds))
    else:
        bin_s = "N/A"

    metrics = payload.get("metrics")
    occ_mae = occ_mape = inflow_mae = outflow_mae = None
    if isinstance(metrics, dict):
        occ = metrics.get("occupancy")
        if isinstance(occ, dict):
            occ_mae = occ.get("mae")
            occ_mape = occ.get("mape_excluding_gt_zero")
        inf = metrics.get("inflow")
        if isinstance(inf, dict):
            inflow_mae = inf.get("mae")
        outf = metrics.get("outflow")
        if isinstance(outf, dict):
            outflow_mae = outf.get("mae")

    return [
        "## MOT17 Labels-Only Evaluation (Appendix)\n",
        f"- sequence: `{seq}`",
        f"- bin_seconds: `{bin_s}`",
        f"- occupancy MAE/MAPE: {_fmt(occ_mae)} / {_fmt(occ_mape)}",
        f"- inflow/outflow MAE: {_fmt(inflow_mae)} / {_fmt(outflow_mae)}",
        "- notes: labels-only evaluation (det.txt + IoU tracker; no images)\n",
        f"Artifacts: `{_repo_relative_path(path)}`\n",
    ]


def _find_latest_gate_json(eval_dir: Path, video_id: str) -> Path | None:
    candidates = list(eval_dir.glob(f"detector_gate_comparison_{video_id}*.json"))
    if not candidates:
        return None
    candidates.sort(key=lambda p: p.stat().st_mtime, reverse=True)
    return candidates[0]


def _find_latest_qc_json(qc_dir: Path, video_id: str) -> Path | None:
    candidates = list(qc_dir.glob(f"video_qc_{video_id}*.json"))
    if not candidates:
        return None
    candidates.sort(key=lambda p: p.stat().st_mtime, reverse=True)
    return candidates[0]


def _find_latest_latency_json(eval_dir: Path, video_id: str) -> Path | None:
    candidates = list(eval_dir.glob(f"latency_profile_{video_id}*.json"))
    if not candidates:
        return None
    candidates.sort(key=lambda p: p.stat().st_mtime, reverse=True)
    return candidates[0]


def _boolish(v: object) -> str:
    if isinstance(v, bool):
        return "true" if v else "false"
    return "N/A"


def _summarize_qc_one_liner(qc: dict) -> str:
    meta = qc.get("video_metadata")
    flags = qc.get("qc_flags")
    rec = qc.get("recommended_settings")

    duration_s = None
    fps = None
    res = None
    if isinstance(meta, dict):
        duration_s = meta.get("duration_seconds")
        fps = meta.get("fps")
        resolution = meta.get("resolution")
        if isinstance(resolution, dict):
            w = resolution.get("width")
            h = resolution.get("height")
            if isinstance(w, (int, float)) and isinstance(h, (int, float)):
                res = f"{int(w)}x{int(h)}"

    very_short = None
    too_short = None
    shaky = None
    if isinstance(flags, dict):
        very_short = flags.get("very_short")
        too_short = flags.get("too_short")
        shaky = flags.get("shaky")

    rec_window = None
    rec_bin = None
    if isinstance(rec, dict):
        rec_window = rec.get("recommended_window_seconds")
        rec_bin = rec.get("recommended_forecast_bin_seconds")

    parts: list[str] = []
    if isinstance(duration_s, (int, float)):
        parts.append(f"duration={float(duration_s):.2f}s")
    else:
        parts.append("duration=N/A")

    if isinstance(fps, (int, float)):
        parts.append(f"fps={float(fps):.2f}")
    else:
        parts.append("fps=N/A")

    parts.append(f"res={res or 'N/A'}")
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
    comp = gate.get("comparison_vs_first")
    if isinstance(comp, dict):
        baseline = comp.get("baseline_label")

    weights = gate.get("weights")
    if isinstance(weights, list):
        labels = []
        for w in weights:
            if isinstance(w, dict) and "label" in w:
                labels.append(str(w.get("label")))
        if labels:
            lines.append(f"- gate weights compared: {', '.join(labels)}")

    if baseline is not None:
        lines.append(f"- gate baseline label: {baseline}")

    metrics_by_weight = gate.get("metrics_by_weight")
    if isinstance(metrics_by_weight, dict) and baseline in metrics_by_weight:
        bm = metrics_by_weight.get(baseline)
        if isinstance(bm, dict):
            lines.append(f"- gate baseline MAE/MAPE: {_fmt(bm.get('mae'))} / {_fmt(bm.get('mape_excluding_gt_zero'))}")

    best_label = None
    best_mae = None
    if isinstance(metrics_by_weight, dict):
        for label, m in metrics_by_weight.items():
            if not isinstance(m, dict):
                continue
            mae = m.get("mae")
            if isinstance(mae, (int, float)):
                if best_mae is None or float(mae) < best_mae:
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


def _fmt(x: float | None) -> str:
    if x is None:
        return "N/A"
    return f"{x:.4f}" if isinstance(x, float) else str(x)


def main() -> int:
    setup_logging()

    parser = argparse.ArgumentParser(description="QueueFlow Phase 7: consolidated markdown report")
    parser.add_argument("--config", required=True)
    parser.add_argument(
        "--metrics-input-path",
        default=None,
        help="Optional override metrics CSV path (e.g., output_dir/metrics_solutions_<video_id>.csv)",
    )
    parser.add_argument(
        "--metrics-source",
        default=None,
        help="Optional label for the metrics source (e.g., 'solutions' or 'vision')",
    )
    args = parser.parse_args()

    cfg = load_config(args.config)
    video_id = cfg.input_video_path.stem

    metrics_csv = (
        Path(args.metrics_input_path).resolve()
        if args.metrics_input_path is not None
        else (cfg.output_dir / f"metrics_{video_id}.csv").resolve()
    )

    # Auto-fallback: if the default vision metrics CSV is missing, but a Solutions metrics CSV
    # exists in the same output_dir, use it (keeps report runnable with Solutions demo configs).
    if args.metrics_input_path is None and (not metrics_csv.exists()):
        alt = (cfg.output_dir / f"metrics_solutions_{video_id}.csv").resolve()
        if alt.exists():
            metrics_csv = alt
    forecast_csv = (cfg.output_dir / f"forecast_{video_id}.csv").resolve()
    rec_json = (cfg.output_dir / f"recommendations_{video_id}.json").resolve()

    vision_eval_summary = (cfg.output_dir / "eval" / f"vision_eval_summary_{video_id}.json").resolve()
    forecast_eval_summary = (cfg.output_dir / "eval" / f"forecast_eval_summary_{video_id}.json").resolve()

    if not metrics_csv.exists():
        raise SystemExit(f"metrics CSV not found: {metrics_csv}")

    metrics_rows = _read_csv_rows(metrics_csv)
    occupancies = [float(r.get("occupancy", 0.0)) for r in metrics_rows]
    inflows = [float(r.get("inflow", 0.0)) for r in metrics_rows]
    outflows = [float(r.get("outflow", 0.0)) for r in metrics_rows]
    stagnations = [float(r.get("stagnation_ratio", 0.0)) for r in metrics_rows]

    vision_eval = _maybe_read_json(vision_eval_summary)
    forecast_eval = _maybe_read_json(forecast_eval_summary)
    recs = _maybe_read_json(rec_json)

    lines: list[str] = []
    lines.append(f"# QueueFlow Report — {video_id}\n")

    lines.append("## Inputs\n")
    lines.append(f"- config: `{_repo_relative_path(Path(args.config))}`")
    lines.append(f"- video: `{_repo_relative_path(cfg.input_video_path)}`\n")
    lines.append(f"- detector_weights_path: `{cfg.detector_weights_path}`\n")

    # Metrics source display (Solutions vs Vision)
    metrics_source = args.metrics_source
    if metrics_source is None:
        metrics_source = "solutions" if "metrics_solutions_" in metrics_csv.name else "vision"
    lines.append(f"- metrics_source: `{metrics_source}`")
    lines.append(f"- metrics_csv: `{_repo_relative_path(metrics_csv)}`\n")

    qc_dir = (cfg.output_dir / "qc").resolve()
    qc_json_path = _find_latest_qc_json(qc_dir, video_id)
    if qc_json_path is None:
        lines.append("- QC: not available (run scripts/03_inspect_video_qc.py)\n")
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
                lines.append(
                    f"- latency: error reading latency json (empty or invalid): `{_repo_relative_path(latency_json_path)}`\n"
                )
        except Exception as e:
            lines.append(
                f"- latency: error reading latency json: `{_repo_relative_path(latency_json_path)}` ({e})\n"
            )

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
        lines.append("## Forecast Summary (2h baseline)\n")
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
        m = vision_eval["metrics"]
        lines.append(f"- vision occupancy MAE: {_fmt(m.get('mae'))}")
        lines.append(f"- vision occupancy RMSE: {_fmt(m.get('rmse'))}")
        lines.append(f"- vision occupancy MAPE (excluding gt=0): {_fmt(m.get('mape_excluding_gt_zero'))}\n")
    else:
        lines.append("- vision eval: not available\n")

    if forecast_eval and isinstance(forecast_eval.get("metrics"), dict):
        lines.append("- forecast eval: see forecast_eval_summary JSON (may be null if series too short)\n")
    else:
        lines.append("- forecast eval: not available\n")

    # Appendix: MOT17 labels-only evaluation (auto-discovered)
    lines.extend(_render_mot17_appendix_lines())

    # Appendix: MOT17 full-images evaluation (auto-discovered)
    lines.extend(_render_mot17_full_appendix_lines())

    gate_eval_dir = (cfg.output_dir / "eval").resolve()
    gate_json_path = _find_latest_gate_json(gate_eval_dir, video_id)
    if gate_json_path is not None:
        gate = _maybe_read_json(gate_json_path)
        if gate and isinstance(gate, dict):
            lines.append("### Detector KPI Gate\n")
            lines.append(f"Artifacts: `{_repo_relative_path(gate_json_path)}`\n")
            lines.extend(_summarize_gate(gate))
            lines.append("")

    out_path = (cfg.output_dir / f"report_{video_id}.md").resolve()
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text("\n".join(lines) + "\n", encoding="utf-8")

    info("report_done", video_id=video_id, report_md=str(out_path))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
