from __future__ import annotations

import os
import subprocess
import sys
import zipfile
from pathlib import Path


def _touch(path: Path, *, mtime: int) -> None:
    os.utime(path, (mtime, mtime))


def _read_kv(path: Path) -> dict[str, str]:
    out: dict[str, str] = {}
    for line in path.read_text(encoding="utf-8").splitlines():
        if not line.strip():
            continue
        k, v = line.split("=", 1)
        out[k] = v
    return out


def test_pick_latest_pack_copies_and_zips(tmp_path: Path) -> None:
    appendix_root = tmp_path / "data/processed/thesis_appendix_pack"
    results_root = tmp_path / "data/processed/thesis_results"
    out_dir = tmp_path / "data/processed/release_assets_tmp"
    gh_out = tmp_path / "outputs.txt"

    appendix_root.mkdir(parents=True, exist_ok=True)
    results_root.mkdir(parents=True, exist_ok=True)

    # Two appendix zips + matching folder packs (zip stem folder)
    old_stamp = "20250101_000000"
    new_stamp = "20250101_010000"

    old_zip = appendix_root / f"{old_stamp}.zip"
    new_zip = appendix_root / f"{new_stamp}.zip"
    old_zip.write_bytes(b"old")
    new_zip.write_bytes(b"new")

    (appendix_root / old_stamp).mkdir(parents=True, exist_ok=True)
    new_pack_dir = appendix_root / new_stamp
    new_pack_dir.mkdir(parents=True, exist_ok=True)
    (new_pack_dir / "evaluation.docx").write_bytes(b"docx")
    (new_pack_dir / "evaluation.pdf").write_bytes(b"pdf")

    _touch(old_zip, mtime=1)
    _touch(new_zip, mtime=2)

    # Two thesis_results dirs; latest must contain results_pack.md
    old_res = results_root / old_stamp
    new_res = results_root / new_stamp
    (old_res / "figures").mkdir(parents=True, exist_ok=True)
    (new_res / "figures").mkdir(parents=True, exist_ok=True)
    (old_res / "results_pack.md").write_text("# old\n", encoding="utf-8")
    (new_res / "results_pack.md").write_text("# new\n", encoding="utf-8")
    (new_res / "figures/fig_01.pdf").write_bytes(b"%PDF-1.4\n")

    _touch(old_res / "results_pack.md", mtime=1)
    _touch(new_res / "results_pack.md", mtime=2)

    script = Path(__file__).resolve().parents[1] / "scripts/32_pick_latest_pack.py"

    result = subprocess.run(
        [
            sys.executable,
            str(script),
            "--appendix_root",
            str(appendix_root),
            "--results_root",
            str(results_root),
            "--out_dir",
            str(out_dir),
            "--copy-appendix-zip",
            "--appendix-zip-name",
            "appendix_pack.zip",
            "--make-results-zip",
            "--results-zip-name",
            "thesis_results.zip",
            "--copy-docx",
            "--copy-pdf",
            "--github-output",
            str(gh_out),
        ],
        check=False,
        capture_output=True,
        text=True,
        cwd=str(tmp_path),
    )
    assert result.returncode == 0, result.stdout + "\n" + result.stderr

    kv = _read_kv(gh_out)

    appendix_zip = Path(kv["appendix_zip"])
    assert appendix_zip.name == "appendix_pack.zip"
    assert appendix_zip.exists()
    assert appendix_zip.read_bytes() == b"new"

    results_zip = Path(kv["thesis_results_zip"])
    assert results_zip.name == "thesis_results.zip"
    assert results_zip.exists()

    with zipfile.ZipFile(results_zip, "r") as zf:
        names = set(zf.namelist())

    assert "results_pack.md" in names
    assert "figures/fig_01.pdf" in names

    docx = Path(kv["evaluation_docx"])
    pdf = Path(kv["evaluation_pdf"])
    assert docx.exists() and docx.name == "evaluation.docx"
    assert pdf.exists() and pdf.name == "evaluation.pdf"


def test_pick_latest_pack_tiebreaks_by_name(tmp_path: Path) -> None:
    appendix_root = tmp_path / "data/processed/thesis_appendix_pack"
    results_root = tmp_path / "data/processed/thesis_results"
    out_dir = tmp_path / "out"
    gh_out = tmp_path / "outputs.txt"

    appendix_root.mkdir(parents=True, exist_ok=True)
    results_root.mkdir(parents=True, exist_ok=True)

    a = appendix_root / "20250101_000000.zip"
    b = appendix_root / "20250101_000001.zip"
    a.write_bytes(b"a")
    b.write_bytes(b"b")

    # Same mtime; should pick lexicographically later name.
    _touch(a, mtime=10)
    _touch(b, mtime=10)

    # Minimal results root; we won't make results zip in this test.
    (results_root / "20250101_000000").mkdir(parents=True, exist_ok=True)
    (results_root / "20250101_000000/results_pack.md").write_text("# ok\n", encoding="utf-8")

    script = Path(__file__).resolve().parents[1] / "scripts/32_pick_latest_pack.py"

    result = subprocess.run(
        [
            sys.executable,
            str(script),
            "--appendix_root",
            str(appendix_root),
            "--results_root",
            str(results_root),
            "--out_dir",
            str(out_dir),
            "--copy-appendix-zip",
            "--appendix-zip-name",
            "appendix_pack.zip",
            "--github-output",
            str(gh_out),
        ],
        check=False,
        capture_output=True,
        text=True,
        cwd=str(tmp_path),
    )
    assert result.returncode == 0, result.stdout + "\n" + result.stderr

    kv = _read_kv(gh_out)
    appendix_zip = Path(kv["appendix_zip"])
    assert appendix_zip.exists()
    assert appendix_zip.read_bytes() == b"b"
