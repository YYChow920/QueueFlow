#!/usr/bin/env python3
from __future__ import annotations

import argparse
import os
import shutil
import sys
import zipfile
from dataclasses import dataclass
from pathlib import Path


@dataclass(frozen=True)
class PickedAssets:
    appendix_zip: Path
    thesis_results_zip: Path | None
    evaluation_docx: Path | None
    evaluation_pdf: Path | None


def _queueflow_root() -> Path:
    return Path(__file__).resolve().parents[1]


def _resolve_path(base: Path, raw: str | None) -> Path | None:
    if raw is None:
        return None
    p = Path(raw)
    if not p.is_absolute():
        p = (base / p).resolve()
    return p


def _pick_newest_by_mtime(paths: list[Path]) -> Path | None:
    if not paths:
        return None
    return max(paths, key=lambda p: (p.stat().st_mtime, p.name))


def _find_latest_appendix_zip(appendix_root: Path) -> Path | None:
    if not appendix_root.exists():
        return None
    zips = [p for p in appendix_root.glob("*.zip") if p.is_file()]
    return _pick_newest_by_mtime(zips)


def _find_latest_results_dir(results_root: Path) -> Path | None:
    if not results_root.exists():
        return None
    candidates = [
        p for p in results_root.glob("*") if p.is_dir() and (p / "results_pack.md").exists()
    ]
    return _pick_newest_by_mtime(candidates)


def _zip_deterministic(src_dir: Path, zip_path: Path) -> None:
    zip_path.parent.mkdir(parents=True, exist_ok=True)

    constant_dt = (1980, 1, 1, 0, 0, 0)
    all_files = [p for p in src_dir.rglob("*") if p.is_file()]
    all_files.sort(key=lambda p: p.relative_to(src_dir).as_posix())

    with zipfile.ZipFile(zip_path, mode="w", compression=zipfile.ZIP_DEFLATED) as zf:
        for p in all_files:
            rel = p.relative_to(src_dir).as_posix()
            data = p.read_bytes()
            info = zipfile.ZipInfo(filename=rel, date_time=constant_dt)
            info.compress_type = zipfile.ZIP_DEFLATED
            info.external_attr = 0o644 << 16
            zf.writestr(info, data)


def _maybe_copy(src: Path | None, dst: Path) -> Path | None:
    if src is None:
        return None
    if not src.exists():
        return None
    dst.parent.mkdir(parents=True, exist_ok=True)
    shutil.copy2(src, dst)
    return dst


def _append_kv(out_path: Path | None, key: str, value: str) -> None:
    line = f"{key}={value}\n"
    if out_path is None:
        print(line, end="")
        return
    out_path.parent.mkdir(parents=True, exist_ok=True)
    with out_path.open("a", encoding="utf-8") as f:
        f.write(line)


def pick_assets(
    *,
    appendix_root: Path,
    results_root: Path,
    out_dir: Path,
    copy_appendix_zip: bool,
    appendix_zip_name: str,
    make_results_zip: bool,
    results_zip_name: str,
    copy_docx: bool,
    copy_pdf: bool,
) -> PickedAssets:
    latest_appendix_zip = _find_latest_appendix_zip(appendix_root)
    if latest_appendix_zip is None:
        raise SystemExit(f"[QueueFlow] No appendix zip found under: {appendix_root}")

    out_dir.mkdir(parents=True, exist_ok=True)

    appendix_zip_out = latest_appendix_zip
    if copy_appendix_zip:
        appendix_zip_out = out_dir / appendix_zip_name
        shutil.copy2(latest_appendix_zip, appendix_zip_out)

    latest_results_dir = _find_latest_results_dir(results_root)
    thesis_results_zip_out: Path | None = None
    if make_results_zip:
        if latest_results_dir is None:
            raise SystemExit(
                f"[QueueFlow] No thesis results dir found under: {results_root} (expected */results_pack.md)"
            )
        thesis_results_zip_out = out_dir / results_zip_name
        _zip_deterministic(latest_results_dir, thesis_results_zip_out)

    evaluation_docx_out: Path | None = None
    evaluation_pdf_out: Path | None = None

    # If the appendix zip is <root>/<stamp>.zip, the folder pack is usually <root>/<stamp>/
    pack_dir = latest_appendix_zip.with_suffix("")
    if pack_dir.exists() and pack_dir.is_dir():
        if copy_docx:
            evaluation_docx_out = _maybe_copy(pack_dir / "evaluation.docx", out_dir / "evaluation.docx")
        if copy_pdf:
            evaluation_pdf_out = _maybe_copy(pack_dir / "evaluation.pdf", out_dir / "evaluation.pdf")

    return PickedAssets(
        appendix_zip=appendix_zip_out,
        thesis_results_zip=thesis_results_zip_out,
        evaluation_docx=evaluation_docx_out,
        evaluation_pdf=evaluation_pdf_out,
    )


def main(argv: list[str]) -> int:
    base = _queueflow_root()

    parser = argparse.ArgumentParser(
        description=(
            "Pick the newest appendix/results packs deterministically and emit paths for CI workflows. "
            "Optionally copies/renames assets into a stable out_dir."
        )
    )
    parser.add_argument(
        "--appendix_root",
        default="data/processed/thesis_appendix_pack",
        help="Directory containing timestamped appendix pack zips (default: data/processed/thesis_appendix_pack)",
    )
    parser.add_argument(
        "--results_root",
        default="data/processed/thesis_results",
        help="Directory containing timestamped thesis results dirs (default: data/processed/thesis_results)",
    )
    parser.add_argument(
        "--out_dir",
        required=True,
        help="Directory to place stable-named assets (created if missing)",
    )

    parser.add_argument(
        "--copy-appendix-zip",
        action="store_true",
        help="Copy newest appendix zip into out_dir with a stable name",
    )
    parser.add_argument(
        "--appendix-zip-name",
        default="appendix_pack.zip",
        help="Filename to use when --copy-appendix-zip is set (default: appendix_pack.zip)",
    )

    parser.add_argument(
        "--make-results-zip",
        action="store_true",
        help="Zip the newest thesis_results/* dir into out_dir",
    )
    parser.add_argument(
        "--results-zip-name",
        default="thesis_results.zip",
        help="Filename to use for the thesis results zip (default: thesis_results.zip)",
    )

    parser.add_argument(
        "--copy-docx",
        action="store_true",
        help="If evaluation.docx exists in the latest appendix folder pack, copy it to out_dir",
    )
    parser.add_argument(
        "--copy-pdf",
        action="store_true",
        help="If evaluation.pdf exists in the latest appendix folder pack, copy it to out_dir",
    )

    parser.add_argument(
        "--github-output",
        default=None,
        help="Path to write GitHub Actions outputs (e.g. $GITHUB_OUTPUT). If omitted, prints key=value lines.",
    )

    args = parser.parse_args(argv)

    appendix_root = _resolve_path(base, str(args.appendix_root))
    results_root = _resolve_path(base, str(args.results_root))
    out_dir = _resolve_path(base, str(args.out_dir))
    github_output = _resolve_path(Path.cwd(), args.github_output) if args.github_output else None

    assert appendix_root is not None
    assert results_root is not None
    assert out_dir is not None

    try:
        assets = pick_assets(
            appendix_root=appendix_root,
            results_root=results_root,
            out_dir=out_dir,
            copy_appendix_zip=bool(args.copy_appendix_zip),
            appendix_zip_name=str(args.appendix_zip_name),
            make_results_zip=bool(args.make_results_zip),
            results_zip_name=str(args.results_zip_name),
            copy_docx=bool(args.copy_docx),
            copy_pdf=bool(args.copy_pdf),
        )
    except SystemExit as e:
        msg = str(e)
        if msg:
            print(msg)
        return 2

    _append_kv(github_output, "appendix_zip", str(assets.appendix_zip))

    if assets.thesis_results_zip is not None:
        _append_kv(github_output, "thesis_results_zip", str(assets.thesis_results_zip))
    else:
        _append_kv(github_output, "thesis_results_zip", "")

    _append_kv(github_output, "evaluation_docx", str(assets.evaluation_docx) if assets.evaluation_docx else "")
    _append_kv(github_output, "evaluation_pdf", str(assets.evaluation_pdf) if assets.evaluation_pdf else "")

    return 0


if __name__ == "__main__":
    raise SystemExit(main(sys.argv[1:]))
