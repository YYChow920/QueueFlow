#!/usr/bin/env python3
from __future__ import annotations

import argparse
import csv
import json
import re
import sys
from dataclasses import dataclass
from datetime import datetime
from pathlib import Path
from statistics import mean


@dataclass(frozen=True)
class DiscoveredArtefacts:
    results_dir: Path
    results_pack_md: Path
    figures: list[Path]
    tables_csv: list[Path]
    tables_md: list[Path]
    tables_tex: list[Path]


def _repo_root() -> Path:
    return Path(__file__).resolve().parents[1]


def _find_latest_dir_with_file(base_dir: Path, required_rel: str) -> Path | None:
    if not base_dir.exists():
        return None
    candidates = [p for p in base_dir.glob("*") if p.is_dir() and (p / required_rel).exists()]
    if not candidates:
        return None
    candidates.sort(key=lambda p: p.stat().st_mtime, reverse=True)
    return candidates[0]


def _safe_relpath(path: Path, *, repo_root: Path) -> str:
    try:
        return path.resolve().relative_to(repo_root.resolve()).as_posix()
    except Exception:
        # Last resort: use just the filename to avoid leaking absolute paths
        return path.name


def _read_text(path: Path) -> str:
    return path.read_text(encoding="utf-8")


def _write_text(path: Path, text: str) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(text, encoding="utf-8")


def _discover_results_dir(results_dir_arg: str | None, *, repo_root: Path) -> Path:
    if results_dir_arg:
        p = Path(results_dir_arg)
        if not p.is_absolute():
            p = repo_root / p
        p = p.resolve()
        if not (p / "results_pack.md").exists():
            raise SystemExit(f"[QueueFlow] results_dir missing results_pack.md: {p}")
        return p

    latest = _find_latest_dir_with_file(repo_root / "data/processed/thesis_results", "results_pack.md")
    if latest is None:
        raise SystemExit(
            "[QueueFlow] No thesis results pack found. Run: python scripts/28_build_thesis_results_pack.py"
        )
    return latest


def _extract_paths_from_results_pack(md: str) -> tuple[list[str], list[str]]:
    # Extract relative paths listed in results_pack.md.
    # Supports both markdown links [label](path) and plain bullets like '- figures/xxx.pdf (and .png)'
    fig_paths: list[str] = []
    table_paths: list[str] = []

    for m in re.finditer(r"\[([^\]]+)\]\(([^)]+)\)", md):
        href = m.group(2).strip()
        if href.startswith("figures/"):
            fig_paths.append(href)
        if href.startswith("tables/"):
            table_paths.append(href)

    for line in md.splitlines():
        s = line.strip()
        if not s.startswith("-"):
            continue
        m_fig = re.search(r"(figures/[A-Za-z0-9_\-\.]+\.(?:pdf|png))", s)
        if m_fig:
            fig_paths.append(m_fig.group(1))
        m_tbl = re.search(r"(tables/[A-Za-z0-9_\-\.]+\.(?:csv|md|tex))", s)
        if m_tbl:
            table_paths.append(m_tbl.group(1))

    def dedup(items: list[str]) -> list[str]:
        seen: set[str] = set()
        out: list[str] = []
        for x in items:
            if x in seen:
                continue
            seen.add(x)
            out.append(x)
        return out

    return dedup(fig_paths), dedup(table_paths)


def _discover_artefacts(results_dir: Path) -> DiscoveredArtefacts:
    results_pack_md = results_dir / "results_pack.md"
    md = _read_text(results_pack_md)
    fig_rel, table_rel = _extract_paths_from_results_pack(md)

    # Prefer the parsed list, but fall back to directory scans.
    figures_dir = results_dir / "figures"
    tables_dir = results_dir / "tables"

    figures: list[Path] = []
    for rel in fig_rel:
        p = results_dir / rel
        if p.exists():
            figures.append(p)

    if figures_dir.exists():
        # Include all PDFs, deterministic order.
        for p in sorted(figures_dir.glob("*.pdf")):
            if p not in figures:
                figures.append(p)

    tables_csv: list[Path] = []
    tables_md: list[Path] = []
    tables_tex: list[Path] = []

    for rel in table_rel:
        p = results_dir / rel
        if not p.exists():
            continue
        if p.suffix == ".csv":
            tables_csv.append(p)
        elif p.suffix == ".md":
            tables_md.append(p)
        elif p.suffix == ".tex":
            tables_tex.append(p)

    if tables_dir.exists():
        for p in sorted(tables_dir.glob("*.csv")):
            if p not in tables_csv:
                tables_csv.append(p)
        for p in sorted(tables_dir.glob("*.md")):
            if p not in tables_md:
                tables_md.append(p)
        for p in sorted(tables_dir.glob("*.tex")):
            if p not in tables_tex:
                tables_tex.append(p)

    return DiscoveredArtefacts(
        results_dir=results_dir,
        results_pack_md=results_pack_md,
        figures=figures,
        tables_csv=tables_csv,
        tables_md=tables_md,
        tables_tex=tables_tex,
    )


def _sentence_case(s: str) -> str:
    s = s.strip()
    if not s:
        return s
    return s[0].upper() + s[1:]


def _title_from_filename(filename: str, *, title_style: str) -> str:
    stem = Path(filename).stem
    stem = re.sub(r"^fig_\d+_?", "", stem)
    stem = stem.replace("_", " ").strip()

    mapping = {
        "occupancy timeseries": "Queue occupancy over time",
        "inout timeseries": "Inflow and outflow over time",
        "latency breakdown": "Latency breakdown by pipeline stage",
        "clip summary bar": "Per-clip summary metrics",
        "forecast vs actual": "Forecast vs actual queue occupancy",
    }

    key = stem.lower()
    for k, v in mapping.items():
        if k in key:
            stem = v
            break

    if title_style == "sentence case":
        return _sentence_case(stem)
    return stem.title()


def _describe_figure(fig: Path) -> tuple[str, str]:
    # Returns (caption_body, description_body)
    name = fig.name.lower()
    if "occupancy" in name:
        caption = (
            "This figure shows the estimated number of people in the region of interest (ROI) across time bins. "
            "Occupancy is computed from tracking IDs and is reported as a count of people per time bin. "
            "Use this plot to identify periods of steady accumulation, clearing, and any transient spikes."
        )
        desc = (
            "A time-series line plot of queue occupancy (people) over time. "
            "The series rises during arrivals and falls during departures, highlighting periods of congestion and clearance."
        )
        return caption, desc

    if "inout" in name or "in_out" in name or "in-out" in name:
        caption = (
            "This figure plots inflow and outflow counts across time bins, measured via virtual entry/exit lines. "
            "Positive flow indicates people entering the ROI and leaving it, respectively. "
            "Compare inflow vs outflow to understand net accumulation dynamics."
        )
        desc = (
            "A time-series plot with two series: inflow and outflow counts per time bin. "
            "Differences between the two series explain changes in occupancy over the same interval."
        )
        return caption, desc

    if "latency" in name:
        caption = (
            "This figure summarises end-to-end runtime latency by stage (e.g., ingest, detection/tracking, aggregation, forecasting, reporting). "
            "Latency is reported in milliseconds and reflects the feasibility of near-real-time updates at the chosen sampling rate. "
            "Use the stage breakdown to identify bottlenecks and optimisation targets."
        )
        desc = (
            "A bar chart breaking down processing latency by pipeline stage, in milliseconds. "
            "Larger bars indicate stages that dominate runtime and may constrain update frequency."
        )
        return caption, desc

    if "clip_summary" in name or "summary" in name:
        caption = (
            "This figure compares derived metrics across evaluated clips (or clip–pipeline variants). "
            "It provides a compact overview for cross-clip consistency checks and highlights outliers that may reflect calibration differences or video conditions."
        )
        desc = (
            "A categorical bar chart comparing summary metrics across multiple clips. "
            "Bars allow quick identification of outliers and differences between pipelines."
        )
        return caption, desc

    if "forecast" in name:
        caption = (
            "This figure compares a forecasting model’s predicted occupancy against the observed occupancy derived from the vision pipeline. "
            "Forecast error is assessed with standard metrics such as RMSE or MAPE when available. "
            "Use this plot to judge whether prediction tracks trend and level over the forecast horizon."
        )
        desc = (
            "A plot comparing forecasted queue occupancy to observed occupancy across time. "
            "The distance between curves indicates prediction error, especially during rapid changes."
        )
        return caption, desc

    caption = (
        "This figure presents a derived output from the QueueFlow pipeline. "
        "See the Results Pack for the underlying artefacts and table summaries."
    )
    desc = "A figure generated from derived evaluation artefacts produced by the QueueFlow pipeline."
    return caption, desc


def _read_csv_numeric_summary(path: Path, *, max_rows: int = 200) -> dict[str, float]:
    # Returns a small set of headline numeric summaries.
    # Only uses stdlib csv to keep dependencies minimal.
    summaries: dict[str, float] = {}
    try:
        with path.open("r", encoding="utf-8", newline="") as f:
            reader = csv.DictReader(f)
            rows = []
            for i, row in enumerate(reader):
                if i >= max_rows:
                    break
                rows.append(row)
    except Exception:
        return summaries

    if not rows:
        return summaries

    columns = list(rows[0].keys())
    numeric_values: dict[str, list[float]] = {c: [] for c in columns}

    for row in rows:
        for c in columns:
            v = row.get(c)
            if v is None:
                continue
            s = str(v).strip()
            if s == "" or s.lower() in {"nan", "none"}:
                continue
            try:
                numeric_values[c].append(float(s))
            except ValueError:
                continue

    # Prioritise a few common metric columns.
    priority_patterns = [
        r"latency.*p50",
        r"latency.*p95",
        r"p50",
        r"p95",
        r"occupancy.*mean",
        r"occupancy.*max",
        r"mae",
        r"mape",
        r"rmse",
    ]

    def pick_col(pattern: str) -> str | None:
        rx = re.compile(pattern, re.IGNORECASE)
        for c in columns:
            if rx.search(c) and numeric_values.get(c):
                return c
        return None

    picked: list[str] = []
    for pat in priority_patterns:
        c = pick_col(pat)
        if c and c not in picked:
            picked.append(c)

    # Add up to two more numeric columns if nothing matched.
    if not picked:
        for c in columns:
            if numeric_values.get(c):
                picked.append(c)
            if len(picked) >= 2:
                break

    for c in picked[:5]:
        vals = numeric_values.get(c, [])
        if not vals:
            continue
        summaries[f"{c} (mean)"] = float(mean(vals))
        summaries[f"{c} (max)"] = float(max(vals))

    return summaries


def _load_json(path: Path) -> dict:
    try:
        return json.loads(path.read_text(encoding="utf-8"))
    except Exception:
        return {}


def _discover_mot_summaries(repo_root: Path) -> list[tuple[str, dict]]:
    out: list[tuple[str, dict]] = []

    for base, label in [
        (repo_root / "data/processed/mot17_eval", "MOT17 labels-only"),
        (repo_root / "data/processed/mot17_full_eval", "MOT17 full images"),
    ]:
        if not base.exists():
            continue
        for p in sorted(base.glob("**/eval_summary_*.json")):
            out.append((label, _load_json(p)))
        for p in sorted(base.glob("**/eval_summary_queue.json")):
            out.append((label, _load_json(p)))

    return out


def _render_evaluation_md(
    artefacts: DiscoveredArtefacts,
    *,
    repo_root: Path,
    build_time: str,
) -> str:
    results_rel = _safe_relpath(artefacts.results_dir, repo_root=repo_root)

    lines: list[str] = []
    lines.append("# Evaluation\n\n")
    lines.append(f"- Build time: {build_time}\n")
    lines.append(f"- Results pack: `{results_rel}`\n\n")

    lines.append("## Evaluation Setup\n\n")
    lines.append(
        "Evaluation outputs are generated from derived artefacts produced by QueueFlow. "
        "The write-up references the public demo clip pipeline outputs and (where present) MOT17 benchmark summaries. "
        "No raw video paths or private manifests are included in this document.\n\n"
    )

    lines.append("## Metrics\n\n")
    lines.append(
        "We report queue-counting accuracy using error metrics such as MAE and MAPE where available. "
        "For forecasting, we use standard prediction-error measures (e.g., RMSE/MAPE) when a backtest artefact exists. "
        "Latency is summarised to assess whether the pipeline can support practical update intervals under the chosen sampling configuration.\n\n"
    )

    lines.append("## Results Summary\n\n")
    lines.append("Key highlights from the generated figures and tables:\n\n")

    # Headline values from a couple of tables if present.
    for t in artefacts.tables_csv[:3]:
        summ = _read_csv_numeric_summary(t)
        if not summ:
            continue
        t_rel = _safe_relpath(t, repo_root=repo_root)
        lines.append(f"- From `{t_rel}`:\n")
        for k, v in list(summ.items())[:6]:
            lines.append(f"  - {k}: {v:.3g}\n")

    if not artefacts.tables_csv:
        lines.append("- Tables were not found in the results directory; this section only references figures.\n")

    if artefacts.figures:
        lines.append("\nFigures referenced in this pack:\n\n")
        for i, fig in enumerate(artefacts.figures, start=1):
            lines.append(f"- Fig. {i}: {fig.name}\n")

    lines.append("\n## Limitations\n\n")
    lines.append(
        "Several factors can affect evaluation quality: handheld shake can degrade tracking stability; ROI and line calibration influence counts; "
        "and very short clips may yield too few bins for robust forecasting backtests. "
        "Accordingly, results should be interpreted as derived estimates conditioned on the calibration and video conditions.\n\n"
    )

    mot_summaries = _discover_mot_summaries(repo_root)
    if mot_summaries:
        lines.append("## Benchmark Appendix Summary\n\n")
        lines.append("If present, MOT17 benchmark summaries are included as derived JSON artefacts and summarised here at a high level.\n\n")
        for label, data in mot_summaries[:6]:
            keys = [k for k in ("sequence", "mae", "mape", "occupancy_mae", "inflow_mae", "outflow_mae") if k in data]
            if keys:
                parts = ", ".join(f"{k}={data.get(k)}" for k in keys)
                lines.append(f"- {label}: {parts}\n")
            else:
                lines.append(f"- {label}: summary present (keys vary by run)\n")

    return "".join(lines)


def _render_figure_captions_md(
    artefacts: DiscoveredArtefacts,
    *,
    title_style: str,
) -> str:
    lines: list[str] = []
    lines.append("# Figure Captions\n\n")

    for i, fig in enumerate(artefacts.figures, start=1):
        title = _title_from_filename(fig.name, title_style=title_style)
        caption_body, _ = _describe_figure(fig)
        lines.append(f"## Fig. {i}. {title}\n\n")
        lines.append(caption_body.strip() + "\n\n")

    if not artefacts.figures:
        lines.append("No figures were discovered in the selected results directory.\n")

    return "".join(lines)


def _render_figure_descriptions_md(
    artefacts: DiscoveredArtefacts,
    *,
    title_style: str,
) -> str:
    lines: list[str] = []
    lines.append("# Figure Descriptions (Accessibility)\n\n")

    for i, fig in enumerate(artefacts.figures, start=1):
        title = _title_from_filename(fig.name, title_style=title_style)
        _, desc = _describe_figure(fig)
        lines.append(f"## Fig. {i}. {title}\n\n")
        lines.append(desc.strip() + "\n\n")

    if not artefacts.figures:
        lines.append("No figures were discovered in the selected results directory.\n")

    return "".join(lines)


def _render_table_notes_md(artefacts: DiscoveredArtefacts, *, repo_root: Path) -> str:
    lines: list[str] = []
    lines.append("# Table Notes\n\n")
    lines.append(
        "General notes: values are derived from QueueFlow outputs. Units and binning parameters depend on the run configuration; "
        "tables report counts (people), rates (people per bin), and error metrics (e.g., MAE/MAPE) where applicable. "
        "Probability notes are omitted unless p-values are explicitly present.\n\n"
    )

    for t in artefacts.tables_csv:
        t_rel = _safe_relpath(t, repo_root=repo_root)
        lines.append(f"## {t.name}\n\n")
        lines.append(f"Source: `{t_rel}`\n\n")

        # Column notes: keep minimal and generic.
        try:
            with t.open("r", encoding="utf-8", newline="") as f:
                reader = csv.reader(f)
                header = next(reader, None)
        except Exception:
            header = None

        if header:
            lines.append("Columns:\n\n")
            for c in header[:25]:
                c_l = c.lower()
                if "mae" in c_l:
                    note = "Mean Absolute Error (lower is better)."
                elif "mape" in c_l:
                    note = "Mean Absolute Percentage Error (lower is better; undefined when denominator is zero)."
                elif "rmse" in c_l:
                    note = "Root Mean Squared Error (penalises large errors)."
                elif "latency" in c_l or c_l.endswith("ms"):
                    note = "Latency in milliseconds (ms)."
                elif "occupancy" in c_l:
                    note = "Estimated number of people in ROI (count)."
                elif "inflow" in c_l:
                    note = "Count of entries across the virtual entry line per bin."
                elif "outflow" in c_l:
                    note = "Count of exits across the virtual exit line per bin."
                else:
                    note = "Derived metric column (see pipeline definitions)."
                lines.append(f"- `{c}`: {note}\n")
            lines.append("\n")

        summ = _read_csv_numeric_summary(t)
        if summ:
            lines.append("Headline values (computed from CSV rows):\n\n")
            for k, v in list(summ.items())[:8]:
                lines.append(f"- {k}: {v:.3g}\n")
            lines.append("\n")

    if not artefacts.tables_csv:
        lines.append("No CSV tables were discovered in the selected results directory.\n")

    return "".join(lines)


def _render_tex_snippet(
    artefacts: DiscoveredArtefacts,
    *,
    repo_root: Path,
    out_dir: Path,
    title_style: str,
) -> str:
    # Use paths relative to out_dir for LaTeX convenience.
    lines: list[str] = []
    lines.append("% Auto-generated by QueueFlow scripts/30_generate_evaluation_writeup.py\n")

    for i, fig in enumerate(artefacts.figures, start=1):
        title = _title_from_filename(fig.name, title_style=title_style)
        fig_pdf = fig
        # Prefer PDF path if given PNG.
        if fig_pdf.suffix.lower() != ".pdf":
            candidate = fig_pdf.with_suffix(".pdf")
            if candidate.exists():
                fig_pdf = candidate

        try:
            rel = fig_pdf.resolve().relative_to(out_dir.resolve()).as_posix()
        except Exception:
            rel = _safe_relpath(fig_pdf, repo_root=repo_root)

        lines.append("\\begin{figure}[t]\n")
        lines.append("  \\centering\n")
        lines.append(f"  \\includegraphics[width=\\linewidth]{{{rel}}}\n")
        lines.append(f"  \\caption{{Fig. {i}. {title}.}}\n")
        lines.append("\\end{figure}\n\n")

    # Include any .tex tables present.
    for t in artefacts.tables_tex:
        try:
            rel = t.resolve().relative_to(out_dir.resolve()).as_posix()
        except Exception:
            rel = _safe_relpath(t, repo_root=repo_root)
        lines.append(f"% Table: {t.name}\n")
        lines.append(f"\\input{{{rel}}}\n\n")

    return "".join(lines)


def parse_args(argv: list[str] | None) -> argparse.Namespace:
    p = argparse.ArgumentParser(description="Generate thesis evaluation write-up snippets from a thesis results pack")
    p.add_argument(
        "--results_dir",
        default=None,
        help="Path to a thesis results pack directory containing results_pack.md (default: newest under data/processed/thesis_results)",
    )
    p.add_argument(
        "--out_dir",
        default="docs/thesis",
        help="Output directory for thesis snippets (default: docs/thesis)",
    )
    p.add_argument(
        "--title_style",
        default="sentence case",
        choices=["sentence case", "title case"],
        help="Figure caption title style (default: sentence case)",
    )
    return p.parse_args(argv)


def main(argv: list[str] | None = None) -> int:
    args = parse_args(argv)
    repo_root = _repo_root()

    results_dir = _discover_results_dir(args.results_dir, repo_root=repo_root)
    out_dir = Path(args.out_dir)
    if not out_dir.is_absolute():
        out_dir = (repo_root / out_dir).resolve()

    artefacts = _discover_artefacts(results_dir)

    build_time = datetime.now().isoformat()

    evaluation_md = _render_evaluation_md(artefacts, repo_root=repo_root, build_time=build_time)
    captions_md = _render_figure_captions_md(artefacts, title_style=args.title_style)
    descriptions_md = _render_figure_descriptions_md(artefacts, title_style=args.title_style)
    table_notes_md = _render_table_notes_md(artefacts, repo_root=repo_root)

    _write_text(out_dir / "evaluation.md", evaluation_md)
    _write_text(out_dir / "figure_captions.md", captions_md)
    _write_text(out_dir / "figure_descriptions.md", descriptions_md)
    _write_text(out_dir / "table_notes.md", table_notes_md)

    # Optional LaTeX snippet
    tex = _render_tex_snippet(artefacts, repo_root=repo_root, out_dir=out_dir, title_style=args.title_style)
    _write_text(out_dir / "evaluation.tex_snippet", tex)

    must_exist = [
        out_dir / "evaluation.md",
        out_dir / "figure_captions.md",
        out_dir / "figure_descriptions.md",
        out_dir / "table_notes.md",
    ]
    missing = [p for p in must_exist if not p.exists() or p.stat().st_size == 0]
    if missing:
        print("[QueueFlow] ERROR: missing generated outputs:")
        for p in missing:
            print(f"- {p}")
        return 2

    print("[QueueFlow] Wrote thesis snippets to:")
    print(str(out_dir))
    return 0


if __name__ == "__main__":
    raise SystemExit(main(sys.argv[1:]))
