#!/usr/bin/env python3
from __future__ import annotations

import argparse
import csv
import json
import math
import sys
from dataclasses import dataclass
from datetime import datetime
from pathlib import Path
from typing import Any, Iterable

# Keep consistent with other scripts: allow `from reporting...` imports.
_SRC_DIR = str(Path(__file__).resolve().parents[1] / "src")
if _SRC_DIR not in sys.path:
    sys.path.insert(0, _SRC_DIR)


@dataclass(frozen=True)
class BatchRow:
    clip_id: str
    pipeline: str
    status: str
    warnings: str
    config_path: str
    elapsed_s: str
    output_dir: str
    report_md: str
    metrics_csv: str
    latency_json: str


def _repo_root() -> Path:
    return Path(__file__).resolve().parents[1]


def _now_stamp() -> str:
    return datetime.now().strftime("%Y%m%d_%H%M%S")


def _read_csv_rows(path: Path) -> list[dict[str, str]]:
    with path.open("r", encoding="utf-8", newline="") as f:
        reader = csv.DictReader(f)
        if reader.fieldnames is None:
            raise ValueError(f"CSV has no header: {path}")
        return [{k: (v or "") for k, v in r.items()} for r in reader]


def _load_batch_summary(batch_summary_csv: Path) -> list[BatchRow]:
    raw = _read_csv_rows(batch_summary_csv)
    rows: list[BatchRow] = []
    for r in raw:
        rows.append(
            BatchRow(
                clip_id=(r.get("clip_id") or "").strip(),
                pipeline=(r.get("pipeline") or "").strip(),
                status=(r.get("status") or "").strip(),
                warnings=(r.get("warnings") or "").strip(),
                config_path=(r.get("config_path") or "").strip(),
                elapsed_s=(r.get("elapsed_s") or "").strip(),
                output_dir=(r.get("output_dir") or "").strip(),
                report_md=(r.get("report_md") or "").strip(),
                metrics_csv=(r.get("metrics_csv") or "").strip(),
                latency_json=(r.get("latency_json") or "").strip(),
            )
        )
    return rows


def _resolve_repo_relative(repo_root: Path, maybe_rel: str) -> Path:
    p = Path(maybe_rel)
    if p.is_absolute():
        return p
    return (repo_root / p).resolve()


def _find_newest_batch_summary(repo_root: Path) -> Path | None:
    candidates = list((repo_root / "data" / "processed" / "batch_runs").glob("**/batch_summary.csv"))
    if not candidates:
        return None
    candidates.sort(key=lambda p: p.stat().st_mtime, reverse=True)
    return candidates[0]


def _select_timeseries_row(rows: list[BatchRow], video_id: str | None) -> BatchRow | None:
    ok = [r for r in rows if r.status.upper() == "OK"]
    if video_id:
        for r in ok:
            if Path(r.metrics_csv).stem.endswith(f"_{video_id}"):
                return r
            # Fallback: output_dir may include video_id
            if video_id in r.output_dir or video_id in r.report_md:
                return r

    # Prefer standard if available.
    for r in ok:
        if (r.pipeline or "").lower() == "standard":
            return r
    return ok[0] if ok else (rows[0] if rows else None)


def _parse_float(s: str) -> float | None:
    try:
        v = float(s)
        if math.isfinite(v):
            return v
    except Exception:
        return None
    return None


def _parse_int(s: str) -> int | None:
    try:
        return int(float(s))
    except Exception:
        return None


def _load_metrics(metrics_csv: Path) -> list[dict[str, str]]:
    if not metrics_csv.exists():
        return []
    return _read_csv_rows(metrics_csv)


def _metrics_series(metrics_rows: list[dict[str, str]], key: str) -> list[float]:
    out: list[float] = []
    for r in metrics_rows:
        v = _parse_float((r.get(key) or "").strip())
        if v is None:
            continue
        out.append(float(v))
    return out


def _metrics_x(metrics_rows: list[dict[str, str]]) -> list[float]:
    for k in ("timestamp_start", "timestamp_end"):
        xs = _metrics_series(metrics_rows, k)
        if xs:
            return xs
    return list(range(len(metrics_rows)))


def _safe_json(path: Path) -> dict[str, Any] | None:
    if not path.exists():
        return None
    payload = json.loads(path.read_text(encoding="utf-8"))
    return payload if isinstance(payload, dict) else None


def _ensure_dir(p: Path) -> None:
    p.mkdir(parents=True, exist_ok=True)


def _write_text(path: Path, text: str) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(text, encoding="utf-8")


def _write_table_csv(path: Path, rows: list[dict[str, Any]], columns: list[str]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8", newline="") as f:
        w = csv.DictWriter(f, fieldnames=columns)
        w.writeheader()
        for r in rows:
            w.writerow({c: r.get(c, "") for c in columns})


def _write_table_md_fallback(path: Path, rows: list[dict[str, Any]], columns: list[str]) -> None:
    def _cell(v: Any) -> str:
        s = "" if v is None else str(v)
        return s.replace("\n", " ")

    header = "| " + " | ".join(columns) + " |\n"
    sep = "| " + " | ".join(["---"] * len(columns)) + " |\n"
    body = "".join(
        "| " + " | ".join(_cell(r.get(c, "")) for c in columns) + " |\n" for r in rows
    )
    _write_text(path, header + sep + body)


def _write_table_tex_fallback(path: Path, rows: list[dict[str, Any]], columns: list[str]) -> None:
    def _esc(s: str) -> str:
        # minimal LaTeX escaping
        return (
            s.replace("\\", "\\\\")
            .replace("_", "\\_")
            .replace("%", "\\%")
            .replace("&", "\\&")
            .replace("#", "\\#")
        )

    col_spec = "l" * len(columns)
    lines: list[str] = []
    lines.append("\\begin{tabular}{%s}" % col_spec)
    lines.append(" \\ ".join(_esc(c) for c in columns) + " \\")
    lines.append("\\hline")
    for r in rows:
        lines.append(" \\ ".join(_esc(str(r.get(c, ""))) for c in columns) + " \\")
    lines.append("\\end{tabular}")
    _write_text(path, "\n".join(lines) + "\n")


def _write_table_all_formats(
    *,
    base_path_no_ext: Path,
    rows: list[dict[str, Any]],
    columns: list[str],
) -> dict[str, str]:
    """Write CSV + Markdown + LaTeX. Returns notes about fallbacks used."""

    notes: dict[str, str] = {}

    csv_path = base_path_no_ext.with_suffix(".csv")
    md_path = base_path_no_ext.with_suffix(".md")
    tex_path = base_path_no_ext.with_suffix(".tex")

    _write_table_csv(csv_path, rows, columns)

    # Markdown / LaTeX: prefer pandas if available.
    try:
        import pandas as pd  # type: ignore

        df = pd.DataFrame(rows, columns=columns)

        try:
            md = df.to_markdown(index=False)
            _write_text(md_path, md + "\n")
        except Exception:
            notes["markdown"] = "pandas.to_markdown unavailable (tabulate missing?) — wrote fallback markdown"
            _write_table_md_fallback(md_path, rows, columns)

        try:
            tex = df.to_latex(index=False, escape=True)
            _write_text(tex_path, tex + "\n")
        except Exception:
            notes["latex"] = "pandas.to_latex unavailable — wrote fallback latex"
            _write_table_tex_fallback(tex_path, rows, columns)

    except Exception:
        notes["pandas"] = "pandas not installed — wrote fallback markdown/latex"
        _write_table_md_fallback(md_path, rows, columns)
        _write_table_tex_fallback(tex_path, rows, columns)

    return notes


def _save_figure(fig: Any, fig_path_no_ext: Path) -> None:
    pdf_path = fig_path_no_ext.with_suffix(".pdf")
    png_path = fig_path_no_ext.with_suffix(".png")
    pdf_path.parent.mkdir(parents=True, exist_ok=True)

    # Always use tight bbox so tick labels never get cut.
    fig.savefig(pdf_path, bbox_inches="tight", pad_inches=0.1)
    fig.savefig(png_path, dpi=300, bbox_inches="tight", pad_inches=0.1)
    try:
        fig.clf()
    except Exception:
        pass


def _plot_occupancy(metrics_rows: list[dict[str, str]], out_path_no_ext: Path, *, title: str) -> bool:
    import matplotlib.pyplot as plt  # type: ignore

    if not metrics_rows:
        fig, ax = plt.subplots(figsize=(8, 3), constrained_layout=True)
        ax.set_title(title)
        ax.text(0.5, 0.5, "No metrics CSV found", ha="center", va="center", transform=ax.transAxes)
        ax.axis("off")
        _save_figure(fig, out_path_no_ext)
        return False

    x = _metrics_x(metrics_rows)
    y = _metrics_series(metrics_rows, "occupancy")
    if not y:
        fig, ax = plt.subplots(figsize=(8, 3), constrained_layout=True)
        ax.set_title(title)
        ax.text(0.5, 0.5, "occupancy column missing", ha="center", va="center", transform=ax.transAxes)
        ax.axis("off")
        _save_figure(fig, out_path_no_ext)
        return False

    n = min(len(x), len(y))
    fig, ax = plt.subplots(figsize=(9, 3.2), constrained_layout=True)
    ax.plot(x[:n], y[:n])
    ax.set_xlabel("time (s)")
    ax.set_ylabel("occupancy")
    ax.set_title(title)
    _save_figure(fig, out_path_no_ext)
    return True


def _plot_inout(metrics_rows: list[dict[str, str]], out_path_no_ext: Path, *, title: str) -> bool:
    import matplotlib.pyplot as plt  # type: ignore

    if not metrics_rows:
        fig, ax = plt.subplots(figsize=(8, 3), constrained_layout=True)
        ax.set_title(title)
        ax.text(0.5, 0.5, "No metrics CSV found", ha="center", va="center", transform=ax.transAxes)
        ax.axis("off")
        _save_figure(fig, out_path_no_ext)
        return False

    x = _metrics_x(metrics_rows)
    inflow = _metrics_series(metrics_rows, "inflow")
    outflow = _metrics_series(metrics_rows, "outflow")

    if not inflow and not outflow:
        fig, ax = plt.subplots(figsize=(8, 3), constrained_layout=True)
        ax.set_title(title)
        ax.text(0.5, 0.5, "inflow/outflow columns missing", ha="center", va="center", transform=ax.transAxes)
        ax.axis("off")
        _save_figure(fig, out_path_no_ext)
        return False

    n = min(len(x), len(inflow) if inflow else len(x), len(outflow) if outflow else len(x))
    fig, ax = plt.subplots(figsize=(9, 3.2), constrained_layout=True)
    if inflow:
        ax.plot(x[:n], inflow[:n], label="inflow")
    if outflow:
        ax.plot(x[:n], outflow[:n], label="outflow")
    ax.set_xlabel("time (s)")
    ax.set_ylabel("count")
    ax.set_title(title)
    ax.legend()
    _save_figure(fig, out_path_no_ext)
    return True


def _plot_latency(latency_payload: dict[str, Any] | None, out_path_no_ext: Path, *, title: str) -> bool:
    import matplotlib.pyplot as plt  # type: ignore

    if not latency_payload:
        fig, ax = plt.subplots(figsize=(8, 3), constrained_layout=True)
        ax.set_title(title)
        ax.text(0.5, 0.5, "No latency profile JSON found", ha="center", va="center", transform=ax.transAxes)
        ax.axis("off")
        _save_figure(fig, out_path_no_ext)
        return False

    per_frame = latency_payload.get("breakdown_ms_per_frame")
    if not isinstance(per_frame, dict):
        fig, ax = plt.subplots(figsize=(8, 3), constrained_layout=True)
        ax.set_title(title)
        ax.text(
            0.5,
            0.5,
            "latency JSON missing breakdown_ms_per_frame",
            ha="center",
            va="center",
            transform=ax.transAxes,
        )
        ax.axis("off")
        _save_figure(fig, out_path_no_ext)
        return False

    keys = ["decode_resize", "detect", "track", "postprocess"]
    vals: list[float] = []
    for k in keys:
        v = per_frame.get(k)
        vals.append(float(v) if isinstance(v, (int, float)) else 0.0)

    fig, ax = plt.subplots(figsize=(7.5, 3.2), constrained_layout=True)
    ax.bar(keys, vals)
    ax.set_ylabel("ms / frame")
    ax.set_title(title)
    _save_figure(fig, out_path_no_ext)
    return True


def _plot_clip_summary_bar(
    clip_stats: list[dict[str, Any]],
    out_path_no_ext: Path,
    *,
    title: str,
    clip_label_style: str,
    clip_label_max_chars: int,
) -> bool:
    import matplotlib.pyplot as plt  # type: ignore
    from reporting.label_format import format_clip_label

    if not clip_stats:
        fig, ax = plt.subplots(figsize=(8, 3), constrained_layout=True)
        ax.set_title(title)
        ax.text(0.5, 0.5, "No OK clips with metrics found", ha="center", va="center", transform=ax.transAxes)
        ax.axis("off")
        _save_figure(fig, out_path_no_ext)
        return False

    clip_ids = [str(r.get("clip_id", "")) for r in clip_stats]
    pipelines = [str(r.get("pipeline", "") or "") for r in clip_stats]

    # Default is clip_id_only; if duplicates exist across pipelines, auto-fallback to disambiguate.
    effective_style = clip_label_style
    if clip_label_style == "clip_id_only" and len(set(clip_ids)) < len(clip_ids):
        effective_style = "clip_id_plus_pipeline"

    labels = [
        format_clip_label(
            clip_id=cid,
            pipeline=pl,
            style=effective_style,
            max_chars=clip_label_max_chars,
        )
        for cid, pl in zip(clip_ids, pipelines)
    ]
    peaks = [float(r.get("peak_occupancy") or 0.0) for r in clip_stats]
    means = [float(r.get("mean_occupancy") or 0.0) for r in clip_stats]

    x = list(range(len(labels)))
    w = 0.4

    fig_w = max(8, 0.8 * len(labels))
    fig, ax = plt.subplots(figsize=(fig_w, 3.6), constrained_layout=True)
    ax.bar([i - w / 2 for i in x], peaks, width=w, label="peak")
    ax.bar([i + w / 2 for i in x], means, width=w, label="mean")
    ax.set_xticks(x)
    ax.set_xticklabels(labels)

    any_multiline = any("\n" in t for t in labels)
    rotation = 0 if any_multiline else 30
    ha = "center" if any_multiline else "right"
    ax.tick_params(axis="x", labelrotation=rotation, labelsize=8)
    for tick in ax.get_xticklabels():
        tick.set_horizontalalignment(ha)

    ax.set_ylabel("occupancy")
    ax.set_title(title)
    ax.legend()
    _save_figure(fig, out_path_no_ext)
    return True


def _maybe_plot_forecast_vs_actual(
    *,
    repo_root: Path,
    selected_row: BatchRow,
    out_path_no_ext: Path,
) -> bool:
    """Plot backtest y_true vs y_pred if forecast eval details exists."""

    import matplotlib.pyplot as plt  # type: ignore

    output_dir = _resolve_repo_relative(repo_root, selected_row.output_dir)
    video_id = Path(_resolve_repo_relative(repo_root, selected_row.metrics_csv)).stem.replace("metrics_", "")

    candidates = [
        output_dir / "eval" / f"forecast_eval_details_{video_id}.csv",
        repo_root / "data" / "processed" / "eval" / f"forecast_eval_details_{video_id}.csv",
    ]
    details_path = next((p for p in candidates if p.exists()), None)
    if details_path is None:
        return False

    rows = _read_csv_rows(details_path)
    occ = [r for r in rows if (r.get("metric") or "") == "occupancy" and (r.get("horizon_step") or "") in {"1", "1.0"}]
    if not occ:
        return False

    xs = []
    y_true = []
    y_pred = []
    for r in occ[:300]:
        t = _parse_float((r.get("target_time_end") or "").strip())
        yt = _parse_float((r.get("y_true") or "").strip())
        yp = _parse_float((r.get("y_pred") or "").strip())
        if t is None or yt is None or yp is None:
            continue
        xs.append(t)
        y_true.append(yt)
        y_pred.append(yp)

    if not xs:
        return False

    fig, ax = plt.subplots(figsize=(9, 3.2), constrained_layout=True)
    ax.plot(xs, y_true, label="y_true")
    ax.plot(xs, y_pred, label="y_pred")
    ax.set_xlabel("time (s)")
    ax.set_ylabel("occupancy")
    ax.set_title("Forecast backtest (horizon=1)")
    ax.legend()
    _save_figure(fig, out_path_no_ext)
    return True


def _gather_mot17_summaries(repo_root: Path) -> list[dict[str, Any]]:
    out: list[dict[str, Any]] = []

    # labels-only
    for p in (repo_root / "data" / "processed" / "mot17_eval").glob("**/eval_summary_*.json"):
        payload = _safe_json(p)
        if not payload:
            continue
        metrics_obj = payload.get("metrics")
        metrics = metrics_obj if isinstance(metrics_obj, dict) else {}
        occ_obj = metrics.get("occupancy")
        occ = occ_obj if isinstance(occ_obj, dict) else {}
        inflow_obj = metrics.get("inflow")
        inflow = inflow_obj if isinstance(inflow_obj, dict) else {}
        outflow_obj = metrics.get("outflow")
        outflow = outflow_obj if isinstance(outflow_obj, dict) else {}
        out.append(
            {
                "type": "mot17_labels_only",
                "sequence": payload.get("sequence", ""),
                "occupancy_mae": occ.get("mae", ""),
                "occupancy_mape": occ.get("mape_excluding_gt_zero", ""),
                "inflow_mae": inflow.get("mae", ""),
                "outflow_mae": outflow.get("mae", ""),
                "summary_json": str(p.relative_to(repo_root)),
            }
        )

    # full images queue metrics
    for p in (repo_root / "data" / "processed" / "mot17_full_eval").glob("**/eval_summary_queue.json"):
        payload = _safe_json(p)
        if not payload:
            continue
        metrics_obj = payload.get("metrics")
        metrics = metrics_obj if isinstance(metrics_obj, dict) else {}
        occ_obj = metrics.get("occupancy")
        occ = occ_obj if isinstance(occ_obj, dict) else {}
        inflow_obj = metrics.get("inflow")
        inflow = inflow_obj if isinstance(inflow_obj, dict) else {}
        outflow_obj = metrics.get("outflow")
        outflow = outflow_obj if isinstance(outflow_obj, dict) else {}
        out.append(
            {
                "type": "mot17_full_images_queue",
                "sequence": payload.get("sequence", ""),
                "occupancy_mae": occ.get("mae", ""),
                "occupancy_mape": occ.get("mape_excluding_gt_zero", ""),
                "inflow_mae": inflow.get("mae", ""),
                "outflow_mae": outflow.get("mae", ""),
                "summary_json": str(p.relative_to(repo_root)),
            }
        )

    if not out:
        out.append(
            {
                "type": "N/A",
                "sequence": "N/A",
                "occupancy_mae": "",
                "occupancy_mape": "",
                "inflow_mae": "",
                "outflow_mae": "",
                "summary_json": "(no MOT17 eval summaries found)",
            }
        )

    return out


def parse_args(argv: list[str] | None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Build thesis-ready figures + tables from existing QueueFlow artefacts")
    parser.add_argument(
        "--batch_summary_csv",
        default=None,
        help="Path to batch_summary.csv. Default: newest under data/processed/batch_runs/**/batch_summary.csv",
    )
    parser.add_argument(
        "--out_dir",
        default=None,
        help="Output directory. Default: data/processed/thesis_results/<timestamp>/",
    )
    parser.add_argument(
        "--video_id_for_timeseries",
        default=None,
        help="Video id to choose the clip for timeseries plots (default: first OK clip).",
    )
    parser.add_argument(
        "--clip-label-style",
        default="clip_id_only",
        choices=["clip_id_only", "clip_id_plus_pipeline", "shorten", "wrap"],
        help="X-axis label style for categorical charts (default: clip_id_only).",
    )
    parser.add_argument(
        "--clip-label-max-chars",
        type=int,
        default=12,
        help="Max characters per line for clip labels when style=shorten/wrap (default: 12).",
    )
    return parser.parse_args(argv)


def main(argv: list[str] | None = None) -> int:
    args = parse_args(argv)
    repo_root = _repo_root()
    import matplotlib

    matplotlib.use("Agg")

    batch_summary_csv = (
        _resolve_repo_relative(repo_root, args.batch_summary_csv)
        if args.batch_summary_csv
        else _find_newest_batch_summary(repo_root)
    )
    if batch_summary_csv is None or not batch_summary_csv.exists():
        print("[QueueFlow] batch_summary.csv not found. Run a batch first:")
        print("  python scripts/23_batch_run_manifest.py --manifest docs/batch_run_manifest_template.csv --continue-on-error --max-clips 1")
        return 2

    out_dir = (
        _resolve_repo_relative(repo_root, args.out_dir)
        if args.out_dir
        else (repo_root / "data" / "processed" / "thesis_results" / _now_stamp()).resolve()
    )
    figures_dir = out_dir / "figures"
    tables_dir = out_dir / "tables"
    _ensure_dir(figures_dir)
    _ensure_dir(tables_dir)

    batch_rows = _load_batch_summary(batch_summary_csv)
    if not batch_rows:
        print(f"[QueueFlow] batch_summary.csv has no rows: {batch_summary_csv}")
        return 2

    selected = _select_timeseries_row(batch_rows, args.video_id_for_timeseries)
    if selected is None:
        print("[QueueFlow] No usable row found in batch summary")
        return 2

    selected_metrics_path = _resolve_repo_relative(repo_root, selected.metrics_csv)
    selected_metrics_rows = _load_metrics(selected_metrics_path)

    # Compute per-clip stats
    clip_stats: list[dict[str, Any]] = []
    latency_rows: list[dict[str, Any]] = []

    for r in batch_rows:
        metrics_path = _resolve_repo_relative(repo_root, r.metrics_csv) if r.metrics_csv else None
        metrics_rows = _load_metrics(metrics_path) if metrics_path else []
        occ = _metrics_series(metrics_rows, "occupancy")
        if r.status.upper() == "OK" and occ:
            clip_stats.append(
                {
                    "clip_id": r.clip_id,
                    "pipeline": r.pipeline,
                    "status": r.status,
                    "warnings": r.warnings,
                    "elapsed_s": r.elapsed_s,
                    "peak_occupancy": max(occ) if occ else "",
                    "mean_occupancy": (sum(occ) / len(occ)) if occ else "",
                    "output_dir": r.output_dir,
                    "report_md": r.report_md,
                }
            )
        else:
            clip_stats.append(
                {
                    "clip_id": r.clip_id,
                    "pipeline": r.pipeline,
                    "status": r.status,
                    "warnings": r.warnings,
                    "elapsed_s": r.elapsed_s,
                    "peak_occupancy": max(occ) if occ else "",
                    "mean_occupancy": (sum(occ) / len(occ)) if occ else "",
                    "output_dir": r.output_dir,
                    "report_md": r.report_md,
                }
            )

        lat_path = _resolve_repo_relative(repo_root, r.latency_json) if r.latency_json else None
        lat = _safe_json(lat_path) if lat_path else None
        per_frame = lat.get("breakdown_ms_per_frame") if isinstance(lat, dict) else None
        latency_rows.append(
            {
                "clip_id": r.clip_id,
                "pipeline": r.pipeline,
                "status": r.status,
                "effective_fps": (lat.get("effective_fps") if isinstance(lat, dict) else ""),
                "ms_decode": (per_frame.get("decode_resize") if isinstance(per_frame, dict) else ""),
                "ms_detect": (per_frame.get("detect") if isinstance(per_frame, dict) else ""),
                "ms_track": (per_frame.get("track") if isinstance(per_frame, dict) else ""),
                "ms_post": (per_frame.get("postprocess") if isinstance(per_frame, dict) else ""),
                "latency_json": r.latency_json,
            }
        )

    # Tables
    table_notes: list[str] = []

    clip_columns = [
        "clip_id",
        "pipeline",
        "status",
        "warnings",
        "elapsed_s",
        "peak_occupancy",
        "mean_occupancy",
        "output_dir",
        "report_md",
    ]
    notes = _write_table_all_formats(
        base_path_no_ext=tables_dir / "table_clip_summary",
        rows=clip_stats,
        columns=clip_columns,
    )
    for v in notes.values():
        table_notes.append(v)

    lat_columns = [
        "clip_id",
        "pipeline",
        "status",
        "effective_fps",
        "ms_decode",
        "ms_detect",
        "ms_track",
        "ms_post",
        "latency_json",
    ]
    notes = _write_table_all_formats(
        base_path_no_ext=tables_dir / "table_latency_summary",
        rows=latency_rows,
        columns=lat_columns,
    )
    for v in notes.values():
        table_notes.append(v)

    mot_rows = _gather_mot17_summaries(repo_root)
    mot_columns = [
        "type",
        "sequence",
        "occupancy_mae",
        "occupancy_mape",
        "inflow_mae",
        "outflow_mae",
        "summary_json",
    ]
    notes = _write_table_all_formats(
        base_path_no_ext=tables_dir / "table_mot17_summary",
        rows=mot_rows,
        columns=mot_columns,
    )
    for v in notes.values():
        table_notes.append(v)

    # Figures
    _plot_occupancy(
        selected_metrics_rows,
        figures_dir / "fig_01_occupancy_timeseries",
        title=f"Occupancy timeseries ({selected.clip_id}, {selected.pipeline})",
    )
    _plot_inout(
        selected_metrics_rows,
        figures_dir / "fig_02_inout_timeseries",
        title=f"Inflow/Outflow timeseries ({selected.clip_id}, {selected.pipeline})",
    )

    selected_latency_path = _resolve_repo_relative(repo_root, selected.latency_json) if selected.latency_json else None
    selected_latency = _safe_json(selected_latency_path) if selected_latency_path else None
    _plot_latency(
        selected_latency,
        figures_dir / "fig_03_latency_breakdown",
        title=f"Latency breakdown (ms/frame) ({selected.clip_id}, {selected.pipeline})",
    )

    _plot_clip_summary_bar(
        clip_stats,
        figures_dir / "fig_04_clip_summary_bar",
        title="Clip summary (peak/mean occupancy)",
        clip_label_style=args.clip_label_style,
        clip_label_max_chars=args.clip_label_max_chars,
    )

    fig05_written = _maybe_plot_forecast_vs_actual(
        repo_root=repo_root,
        selected_row=selected,
        out_path_no_ext=figures_dir / "fig_05_forecast_vs_actual",
    )

    # Results index
    rel_out = out_dir.relative_to(repo_root) if out_dir.is_relative_to(repo_root) else out_dir

    lines: list[str] = []
    lines.append(f"# Thesis Results Pack\n")
    lines.append(f"- created_at: {datetime.now().isoformat()}\n")
    lines.append(f"- source_batch_summary: {batch_summary_csv.relative_to(repo_root) if batch_summary_csv.is_relative_to(repo_root) else batch_summary_csv}\n")
    lines.append(f"- selected_for_timeseries: clip_id={selected.clip_id} pipeline={selected.pipeline}\n")
    lines.append("\n")
    lines.append("## Figures\n")
    lines.append("- figures/fig_01_occupancy_timeseries.pdf (and .png)\n")
    lines.append("- figures/fig_02_inout_timeseries.pdf (and .png)\n")
    lines.append("- figures/fig_03_latency_breakdown.pdf (and .png)\n")
    lines.append("- figures/fig_04_clip_summary_bar.pdf (and .png)\n")
    if fig05_written:
        lines.append("- figures/fig_05_forecast_vs_actual.pdf (and .png)\n")
    else:
        lines.append("- figures/fig_05_forecast_vs_actual: not generated (no forecast backtest artefact found)\n")

    lines.append("\n## Tables\n")
    lines.append("- tables/table_clip_summary.csv + .md + .tex\n")
    lines.append("- tables/table_latency_summary.csv + .md + .tex\n")
    lines.append("- tables/table_mot17_summary.csv + .md + .tex\n")

    if table_notes:
        uniq = []
        seen = set()
        for n in table_notes:
            if n and n not in seen:
                seen.add(n)
                uniq.append(n)
        if uniq:
            lines.append("\n## Notes\n")
            for n in uniq:
                lines.append(f"- {n}\n")

    _write_text(out_dir / "results_pack.md", "".join(lines))

    # Sanity: ensure key outputs exist
    must_exist = [
        out_dir / "results_pack.md",
        figures_dir / "fig_01_occupancy_timeseries.pdf",
        figures_dir / "fig_02_inout_timeseries.pdf",
        tables_dir / "table_clip_summary.csv",
    ]
    missing = [p for p in must_exist if not p.exists() or p.stat().st_size <= 0]
    if missing:
        print("[QueueFlow] ERROR: missing or empty outputs:")
        for p in missing:
            print(f"- {p}")
        return 2

    print("[QueueFlow] Thesis results pack written to:")
    print(str(out_dir))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
