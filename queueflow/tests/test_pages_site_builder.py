from __future__ import annotations

import subprocess
import sys
import zipfile
from pathlib import Path


def test_pages_site_builder_smoke(tmp_path: Path) -> None:
    # Create a fake repo-like structure under tmp_path
    repo_root = tmp_path
    thesis_root = repo_root / "data/processed/thesis_results/20250101_000000"
    (thesis_root / "figures").mkdir(parents=True, exist_ok=True)
    (thesis_root / "tables").mkdir(parents=True, exist_ok=True)
    (thesis_root / "figures/fig_01.pdf").write_bytes(b"%PDF-1.4\n")
    (thesis_root / "tables/table_01.csv").write_text("a,b\n1,2\n", encoding="utf-8")
    (thesis_root / "results_pack.md").write_text(
        "# Results Pack\n\n- [Figure](figures/fig_01.pdf)\n- [Table](tables/table_01.csv)\n",
        encoding="utf-8",
    )

    batch_run = repo_root / "data/processed/batch_runs/20250101_000000"
    batch_run.mkdir(parents=True, exist_ok=True)
    (batch_run / "demo_index.md").write_text("# Demo\n", encoding="utf-8")

    # Fake thesis write-up outputs (for appendix_index.html)
    thesis_dir = repo_root / "docs/thesis"
    thesis_dir.mkdir(parents=True, exist_ok=True)
    (thesis_dir / "evaluation.md").write_text(
        "# Evaluation\n\n- [Fig](data/processed/thesis_results/20250101_000000/figures/fig_01.pdf)\n",
        encoding="utf-8",
    )
    (thesis_dir / "figure_captions.md").write_text("# Captions\n", encoding="utf-8")
    (thesis_dir / "figure_descriptions.md").write_text("# Descriptions\n", encoding="utf-8")
    (thesis_dir / "table_notes.md").write_text("# Notes\n", encoding="utf-8")

    # Fake appendix zip
    appendix_root = repo_root / "data/processed/thesis_appendix_pack"
    appendix_root.mkdir(parents=True, exist_ok=True)
    appendix_zip = appendix_root / "20250101_010101.zip"
    with zipfile.ZipFile(appendix_zip, "w") as zf:
        zf.writestr("APPENDIX_INDEX.md", "# Index\n")

    site_dir = repo_root / "docs/site"

    script = Path(__file__).resolve().parents[1] / "scripts/29_build_pages_site.py"

    result = subprocess.run(
        [
            sys.executable,
            str(script),
            "--thesis_results_root",
            str(thesis_root.parent),
            "--batch_runs_root",
            str(batch_run.parent),
            "--thesis_dir",
            str(thesis_dir),
            "--appendix_root",
            str(appendix_root),
            "--site_dir",
            str(site_dir),
        ],
        check=False,
        capture_output=True,
        text=True,
        cwd=str(repo_root),
    )
    assert result.returncode == 0, result.stdout + "\n" + result.stderr

    assert (site_dir / "index.html").exists()
    assert (site_dir / "results_pack.html").exists()
    assert (site_dir / "results_pack.md").exists()
    assert (site_dir / "assets/site.css").exists()
    assert (site_dir / "figures/fig_01.pdf").exists()
    assert (site_dir / "tables/table_01.csv").exists()
    assert (site_dir / "demo_index.md").exists()
    assert (site_dir / "demo_index.html").exists()
    assert (site_dir / "appendix_index.html").exists()
    assert (site_dir / "downloads/appendix_pack.zip").exists()

    index_text = (site_dir / "index.md").read_text(encoding="utf-8")
    assert "(results_pack.html)" in index_text
    assert "(demo_index.html)" in index_text

    index_html = (site_dir / "index.html").read_text(encoding="utf-8")
    assert "assets/site.css" in index_html
    assert "results_pack.html" in index_html
    assert "demo_index.html" in index_html
    assert "appendix_index.html" in index_html
    assert "downloads/appendix_pack.zip" in index_html

    appendix_html = (site_dir / "appendix_index.html").read_text(encoding="utf-8")
    # Link rewriting: should point to site-local figures/
    assert "figures/fig_01.pdf" in appendix_html
    assert "data/processed/thesis_results" not in appendix_html


def test_pages_site_builder_appendix_missing(tmp_path: Path) -> None:
    repo_root = tmp_path
    thesis_root = repo_root / "data/processed/thesis_results/20250101_000000"
    (thesis_root / "figures").mkdir(parents=True, exist_ok=True)
    (thesis_root / "tables").mkdir(parents=True, exist_ok=True)
    (thesis_root / "figures/fig_01.pdf").write_bytes(b"%PDF-1.4\n")
    (thesis_root / "tables/table_01.csv").write_text("a,b\n1,2\n", encoding="utf-8")
    (thesis_root / "results_pack.md").write_text(
        "# Results Pack\n\n- [Figure](figures/fig_01.pdf)\n- [Table](tables/table_01.csv)\n",
        encoding="utf-8",
    )

    site_dir = repo_root / "docs/site"
    script = Path(__file__).resolve().parents[1] / "scripts/29_build_pages_site.py"

    result = subprocess.run(
        [
            sys.executable,
            str(script),
            "--thesis_results_root",
            str(thesis_root.parent),
            "--batch_runs_root",
            str((repo_root / "data/processed/batch_runs")),
            "--thesis_dir",
            str((repo_root / "docs/thesis")),
            "--appendix_root",
            str((repo_root / "data/processed/thesis_appendix_pack")),
            "--site_dir",
            str(site_dir),
        ],
        check=False,
        capture_output=True,
        text=True,
        cwd=str(repo_root),
    )
    assert result.returncode == 0, result.stdout + "\n" + result.stderr

    index_html = (site_dir / "index.html").read_text(encoding="utf-8")
    assert "results_pack.html" in index_html
    assert "downloads/appendix_pack.zip" not in index_html
