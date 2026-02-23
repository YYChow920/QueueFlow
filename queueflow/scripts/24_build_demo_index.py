from __future__ import annotations

import argparse
import csv
import sys
from pathlib import Path


def _read_csv_rows(path: Path) -> list[dict[str, str]]:
    with path.open("r", encoding="utf-8", newline="") as f:
        return list(csv.DictReader(f))


def _index_by_clip_id(rows: list[dict[str, str]]) -> dict[str, dict[str, str]]:
    out: dict[str, dict[str, str]] = {}
    for r in rows:
        cid = (r.get("clip_id") or "").strip()
        if cid:
            out[cid] = r
    return out


def _md_link(path: str) -> str:
    p = (path or "").strip()
    if not p:
        return "N/A"
    return f"[{p}]({p})"


def main() -> int:
    parser = argparse.ArgumentParser(description="Build a consolidated demo index markdown from a batch summary")
    parser.add_argument("--summary-csv", required=True)
    parser.add_argument(
        "--clip-manifest",
        default=None,
        help="Optional clip metadata CSV (e.g., docs/clip_manifest.csv) with clip_id column",
    )
    parser.add_argument(
        "--out-md",
        default=None,
        help="Optional output path. Default: <batch_dir>/demo_index.md",
    )
    args = parser.parse_args()

    repo_root = Path(__file__).resolve().parents[1]

    summary_path = Path(args.summary_csv).expanduser()
    if not summary_path.is_absolute():
        summary_path = (repo_root / summary_path).resolve()
    if not summary_path.exists():
        print(f"[QueueFlow] Summary CSV not found: {summary_path}", file=sys.stderr)
        return 2

    batch_dir = summary_path.parent
    out_md = (
        Path(args.out_md).expanduser().resolve()
        if args.out_md
        else (batch_dir / "demo_index.md").resolve()
    )

    summary_rows = _read_csv_rows(summary_path)
    clip_meta_by_id: dict[str, dict[str, str]] = {}
    if args.clip_manifest:
        clip_manifest_path = Path(args.clip_manifest).expanduser()
        if not clip_manifest_path.is_absolute():
            clip_manifest_path = (repo_root / clip_manifest_path).resolve()
        if clip_manifest_path.exists():
            clip_meta_by_id = _index_by_clip_id(_read_csv_rows(clip_manifest_path))

    ok = sum(1 for r in summary_rows if (r.get("returncode") or "").strip() == "0")
    total = len(summary_rows)

    lines: list[str] = []
    lines.append("# QueueFlow Demo Index\n")
    lines.append(f"- batch_summary: [{summary_path.relative_to(repo_root).as_posix()}]({summary_path.relative_to(repo_root).as_posix()})")
    lines.append(f"- runs_ok: {ok}/{total}\n")

    lines.append("## Runs\n")
    lines.append("| clip_id | pipeline | status | warnings | rc | elapsed_s | report | metrics | preview | latency | notes |")
    lines.append("|---|---|---|---|---:|---:|---|---|---|---|---|")

    for r in summary_rows:
        cid = (r.get("clip_id") or "").strip()
        pipeline = (r.get("pipeline") or "").strip()
        status = (r.get("status") or "").strip() or "N/A"
        warnings = (r.get("warnings") or "").strip() or ""
        rc = (r.get("returncode") or "").strip()
        elapsed = (r.get("elapsed_s") or "").strip()
        report = _md_link(r.get("report_md") or "")
        metrics = _md_link(r.get("metrics_csv") or "")
        preview = _md_link(r.get("preview_mp4") or "")
        latency = _md_link(r.get("latency_json") or "")

        note_bits: list[str] = []
        meta = clip_meta_by_id.get(cid)
        if meta:
            loc = (meta.get("location_note") or "").strip()
            dur = (meta.get("duration_s") or "").strip()
            weather = (meta.get("weather_note") or "").strip()
            cam = (meta.get("camera_notes (shake/pan)") or "").strip()
            if loc:
                note_bits.append(loc)
            if dur:
                note_bits.append(f"dur={dur}s")
            if weather:
                note_bits.append(weather)
            if cam:
                note_bits.append(cam)
        if (r.get("error") or "").strip():
            note_bits.append("error=" + (r.get("error") or "").strip())

        notes = "; ".join(note_bits) if note_bits else ""

        lines.append(
            f"| {cid} | {pipeline} | {status} | {warnings} | {rc} | {elapsed} | {report} | {metrics} | {preview} | {latency} | {notes} |"
        )

    lines.append("\n## Sharing checklist\n")
    lines.append("- Remove/avoid raw video exports unless approved.")
    lines.append("- Prefer sharing aggregated CSV/MD/JSON artifacts over video.")
    lines.append("- If sharing preview MP4, confirm privacy/consent policy and consider blurring.\n")

    out_md.write_text("\n".join(lines) + "\n", encoding="utf-8")
    print(f"[QueueFlow] Demo index written to: {out_md}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
