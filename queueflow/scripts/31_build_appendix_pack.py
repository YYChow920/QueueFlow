#!/usr/bin/env python3
from __future__ import annotations

import argparse
import shutil
import subprocess
import sys
import zipfile
from dataclasses import dataclass
from datetime import datetime
from pathlib import Path


@dataclass(frozen=True)
class AppendixInputs:
    results_dir: Path
    thesis_dir: Path
    out_dir: Path


def _repo_root() -> Path:
    return Path(__file__).resolve().parents[1]


def _now_stamp() -> str:
    return datetime.now().strftime("%Y%m%d_%H%M%S")


def _find_latest_dir_with_file(base_dir: Path, required_rel: str) -> Path | None:
    if not base_dir.exists():
        return None
    candidates = [p for p in base_dir.glob("*") if p.is_dir() and (p / required_rel).exists()]
    if not candidates:
        return None
    candidates.sort(key=lambda p: p.stat().st_mtime, reverse=True)
    return candidates[0]


def _resolve_dir_arg(repo_root: Path, p: str | None) -> Path | None:
    if not p:
        return None
    path = Path(p)
    if not path.is_absolute():
        path = repo_root / path
    return path.resolve()


def _discover_results_dir(repo_root: Path, results_dir_arg: str | None) -> Path:
    if results_dir_arg:
        p = _resolve_dir_arg(repo_root, results_dir_arg)
        assert p is not None
        if not (p / "results_pack.md").exists():
            raise SystemExit(f"[QueueFlow] results_dir missing results_pack.md: {p}")
        return p

    latest = _find_latest_dir_with_file(repo_root / "data/processed/thesis_results", "results_pack.md")
    if latest is None:
        raise SystemExit(
            "[QueueFlow] No thesis results pack found. Run: python scripts/28_build_thesis_results_pack.py"
        )
    return latest


def _discover_thesis_dir(repo_root: Path, thesis_dir_arg: str | None) -> Path:
    p = _resolve_dir_arg(repo_root, thesis_dir_arg) if thesis_dir_arg else (repo_root / "docs/thesis")
    return p.resolve()


def _discover_out_dir(repo_root: Path, out_dir_arg: str | None) -> Path:
    if out_dir_arg:
        p = _resolve_dir_arg(repo_root, out_dir_arg)
        assert p is not None
        return p
    return (repo_root / "data/processed/thesis_appendix_pack" / _now_stamp()).resolve()


def _require_file(path: Path, *, hint: str) -> None:
    if not path.exists() or path.stat().st_size == 0:
        raise SystemExit(f"[QueueFlow] Missing required file: {path}\nHint: {hint}")


def _copy_file(src: Path, dst: Path) -> None:
    dst.parent.mkdir(parents=True, exist_ok=True)
    shutil.copy2(src, dst)


def _copy_tree(src_dir: Path, dst_dir: Path) -> None:
    if not src_dir.exists():
        return
    for src in sorted(src_dir.rglob("*")):
        if src.is_dir():
            continue
        rel = src.relative_to(src_dir)
        dst = dst_dir / rel
        _copy_file(src, dst)


def _write_index(inputs: AppendixInputs) -> Path:
    out_dir = inputs.out_dir

    text_files = [
        ("evaluation.md", "Evaluation narrative (Markdown)"),
        ("figure_captions.md", "Figure captions"),
        ("figure_descriptions.md", "Figure accessibility descriptions"),
        ("table_notes.md", "Table notes"),
        ("results_pack.md", "Thesis results pack index (source)"),
    ]

    lines: list[str] = []
    lines.append("# Appendix Pack Index")
    lines.append("")
    lines.append("This folder is a shareable appendix pack assembled from derived artefacts only.")
    lines.append("")
    lines.append("## Text outputs")
    for fname, label in text_files:
        p = out_dir / fname
        if p.exists():
            lines.append(f"- [{label}]({fname})")
        else:
            lines.append(f"- {label} (missing: {fname})")

    figs = sorted((out_dir / "figures").glob("*")) if (out_dir / "figures").exists() else []
    tabs = sorted((out_dir / "tables").glob("*")) if (out_dir / "tables").exists() else []

    lines.append("")
    lines.append("## Figures")
    if figs:
        for p in figs:
            rel = p.relative_to(out_dir).as_posix()
            lines.append(f"- [{p.name}]({rel})")
    else:
        lines.append("- (none)")

    lines.append("")
    lines.append("## Tables")
    if tabs:
        for p in tabs:
            rel = p.relative_to(out_dir).as_posix()
            lines.append(f"- [{p.name}]({rel})")
    else:
        lines.append("- (none)")

    index_path = out_dir / "APPENDIX_INDEX.md"
    index_path.write_text("\n".join(lines).rstrip() + "\n", encoding="utf-8")
    return index_path


def _build_zip(out_dir: Path, zip_path: Path) -> None:
    zip_path.parent.mkdir(parents=True, exist_ok=True)

    # Keep stable ordering; minimise metadata variability.
    constant_dt = (1980, 1, 1, 0, 0, 0)

    with zipfile.ZipFile(zip_path, mode="w", compression=zipfile.ZIP_DEFLATED) as zf:
        for p in sorted(out_dir.rglob("*")):
            if p.is_dir():
                continue
            arcname = p.relative_to(out_dir).as_posix()
            data = p.read_bytes()
            info = zipfile.ZipInfo(filename=arcname, date_time=constant_dt)
            info.compress_type = zipfile.ZIP_DEFLATED
            # 0o644 regular file permissions
            info.external_attr = 0o644 << 16
            zf.writestr(info, data)


def _pandoc_available() -> bool:
    return shutil.which("pandoc") is not None


def _pdf_engine_available(engine: str) -> bool:
    return shutil.which(engine) is not None


def _run_pandoc(args: list[str], *, cwd: Path) -> None:
    result = subprocess.run(args, check=False, capture_output=True, text=True, cwd=str(cwd))
    if result.returncode != 0:
        raise RuntimeError(result.stdout + "\n" + result.stderr)


def _maybe_build_docx(
    evaluation_md: Path,
    out_docx: Path,
    *,
    mode: str,
    repo_root: Path,
) -> None:
    if mode == "off":
        print("[QueueFlow] DOCX: disabled")
        return

    if not _pandoc_available():
        msg = "[QueueFlow] DOCX: pandoc not found in PATH; skipping"
        if mode == "on":
            raise SystemExit(msg)
        print(msg)
        return

    print(f"[QueueFlow] DOCX: writing {out_docx}")
    _run_pandoc(
        [
            "pandoc",
            str(evaluation_md),
            "-f",
            "markdown",
            "-t",
            "docx",
            "-o",
            str(out_docx),
        ],
        cwd=repo_root,
    )


def _maybe_build_pdf(
    evaluation_md: Path,
    out_pdf: Path,
    *,
    mode: str,
    pdf_engine: str,
    repo_root: Path,
) -> None:
    if mode == "off":
        print("[QueueFlow] PDF: disabled")
        return

    if not _pandoc_available():
        msg = "[QueueFlow] PDF: pandoc not found in PATH; skipping"
        if mode == "on":
            raise SystemExit(msg)
        print(msg)
        return

    if not _pdf_engine_available(pdf_engine):
        msg = f"[QueueFlow] PDF: missing pdf engine '{pdf_engine}' (install TeX); skipping"
        if mode == "on":
            raise SystemExit(msg)
        print(msg)
        return

    print(f"[QueueFlow] PDF: writing {out_pdf}")
    _run_pandoc(
        [
            "pandoc",
            str(evaluation_md),
            "-o",
            str(out_pdf),
            "--pdf-engine",
            pdf_engine,
        ],
        cwd=repo_root,
    )


def build_pack(
    *,
    results_dir: Path,
    thesis_dir: Path,
    out_dir: Path,
    zip_enabled: bool,
    docx_mode: str,
    pdf_mode: str,
    pdf_engine: str,
) -> tuple[Path, Path | None]:
    repo_root = _repo_root()

    evaluation_md = thesis_dir / "evaluation.md"
    captions_md = thesis_dir / "figure_captions.md"
    descriptions_md = thesis_dir / "figure_descriptions.md"
    table_notes_md = thesis_dir / "table_notes.md"

    hint = "Run: python scripts/30_generate_evaluation_writeup.py"
    _require_file(evaluation_md, hint=hint)
    _require_file(captions_md, hint=hint)
    _require_file(descriptions_md, hint=hint)
    _require_file(table_notes_md, hint=hint)

    out_dir.mkdir(parents=True, exist_ok=False)

    # Copy thesis text outputs
    _copy_file(evaluation_md, out_dir / "evaluation.md")
    _copy_file(captions_md, out_dir / "figure_captions.md")
    _copy_file(descriptions_md, out_dir / "figure_descriptions.md")
    _copy_file(table_notes_md, out_dir / "table_notes.md")

    # Copy results pack index for provenance
    results_pack_md = results_dir / "results_pack.md"
    if results_pack_md.exists():
        _copy_file(results_pack_md, out_dir / "results_pack.md")

    # Copy figures/tables
    _copy_tree(results_dir / "figures", out_dir / "figures")
    _copy_tree(results_dir / "tables", out_dir / "tables")

    inputs = AppendixInputs(results_dir=results_dir, thesis_dir=thesis_dir, out_dir=out_dir)
    index_path = _write_index(inputs)

    # Optional conversions
    try:
        _maybe_build_docx(out_dir / "evaluation.md", out_dir / "evaluation.docx", mode=docx_mode, repo_root=repo_root)
    except SystemExit:
        raise
    except Exception as e:
        if docx_mode == "auto":
            print(f"[QueueFlow] DOCX: skipped due to error: {e}")
        else:
            raise

    try:
        _maybe_build_pdf(
            out_dir / "evaluation.md",
            out_dir / "evaluation.pdf",
            mode=pdf_mode,
            pdf_engine=pdf_engine,
            repo_root=repo_root,
        )
    except SystemExit:
        raise
    except Exception as e:
        if pdf_mode == "auto":
            print(f"[QueueFlow] PDF: skipped due to error: {e}")
        else:
            raise

    zip_path: Path | None = None
    if zip_enabled:
        zip_path = out_dir.with_suffix(".zip")
        print(f"[QueueFlow] ZIP: writing {zip_path}")
        _build_zip(out_dir, zip_path)

    print(f"[QueueFlow] Wrote appendix pack to: {out_dir}")
    print(f"[QueueFlow] Index: {index_path}")
    if zip_path is not None:
        print(f"[QueueFlow] ZIP: {zip_path}")

    return index_path, zip_path


def main(argv: list[str]) -> int:
    repo_root = _repo_root()

    parser = argparse.ArgumentParser(description="Build an appendix pack (folder + zip; optional docx/pdf via pandoc)")
    parser.add_argument(
        "--results_dir",
        default=None,
        help="Path to a specific thesis results pack dir (must contain results_pack.md). Default: newest under data/processed/thesis_results/",
    )
    parser.add_argument(
        "--thesis_dir",
        default=None,
        help="Directory containing thesis write-up outputs (default: docs/thesis)",
    )
    parser.add_argument(
        "--out_dir",
        default=None,
        help="Output directory (default: data/processed/thesis_appendix_pack/<timestamp>/)",
    )
    parser.add_argument("--zip", action=argparse.BooleanOptionalAction, default=True, help="Create a .zip next to out_dir")
    parser.add_argument(
        "--docx",
        choices=["auto", "on", "off"],
        default="auto",
        help="DOCX output via pandoc: auto (skip if missing), on (require), off (disable)",
    )
    parser.add_argument(
        "--pdf",
        choices=["auto", "on", "off"],
        default="auto",
        help="PDF output via pandoc: auto (skip if missing engine), on (require), off (disable)",
    )
    parser.add_argument(
        "--pdf_engine",
        default="xelatex",
        help="PDF engine for pandoc (default: xelatex). Only used when PDF is enabled.",
    )

    args = parser.parse_args(argv)

    results_dir = _discover_results_dir(repo_root, args.results_dir)
    thesis_dir = _discover_thesis_dir(repo_root, args.thesis_dir)
    out_dir = _discover_out_dir(repo_root, args.out_dir)

    try:
        build_pack(
            results_dir=results_dir,
            thesis_dir=thesis_dir,
            out_dir=out_dir,
            zip_enabled=bool(args.zip),
            docx_mode=str(args.docx),
            pdf_mode=str(args.pdf),
            pdf_engine=str(args.pdf_engine),
        )
    except SystemExit as e:
        msg = str(e)
        if msg:
            print(msg)
        return 2
    except Exception as e:
        print(f"[QueueFlow] ERROR: {e}")
        return 1

    return 0


if __name__ == "__main__":
    raise SystemExit(main(sys.argv[1:]))
