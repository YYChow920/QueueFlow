from __future__ import annotations

import subprocess
import sys
import zipfile
from pathlib import Path


def test_build_appendix_pack_smoke(tmp_path: Path) -> None:
    repo_root = tmp_path

    # Fake thesis results pack
    results_dir = repo_root / "data/processed/thesis_results/20250101_000000"
    (results_dir / "figures").mkdir(parents=True, exist_ok=True)
    (results_dir / "tables").mkdir(parents=True, exist_ok=True)
    (results_dir / "results_pack.md").write_text("# Results\n", encoding="utf-8")

    (results_dir / "figures/fig_01_dummy.pdf").write_bytes(b"%PDF-1.4\n")
    (results_dir / "tables/table_01_dummy.csv").write_text("a,b\n1,2\n", encoding="utf-8")

    # Fake thesis write-up outputs
    thesis_dir = repo_root / "docs/thesis"
    thesis_dir.mkdir(parents=True, exist_ok=True)
    (thesis_dir / "evaluation.md").write_text("# Evaluation\n\nHello\n", encoding="utf-8")
    (thesis_dir / "figure_captions.md").write_text("# Figure Captions\n", encoding="utf-8")
    (thesis_dir / "figure_descriptions.md").write_text("# Figure Descriptions\n", encoding="utf-8")
    (thesis_dir / "table_notes.md").write_text("# Table Notes\n", encoding="utf-8")

    out_dir = repo_root / "data/processed/thesis_appendix_pack/20250101_010101"

    script = Path(__file__).resolve().parents[1] / "scripts/31_build_appendix_pack.py"

    result = subprocess.run(
        [
            sys.executable,
            str(script),
            "--results_dir",
            str(results_dir),
            "--thesis_dir",
            str(thesis_dir),
            "--out_dir",
            str(out_dir),
            "--docx=off",
            "--pdf=off",
        ],
        check=False,
        capture_output=True,
        text=True,
        cwd=str(repo_root),
    )
    assert result.returncode == 0, result.stdout + "\n" + result.stderr

    assert out_dir.exists()
    assert (out_dir / "APPENDIX_INDEX.md").exists()

    zip_path = out_dir.with_suffix(".zip")
    assert zip_path.exists()
    assert zip_path.stat().st_size > 0

    with zipfile.ZipFile(zip_path, "r") as zf:
        names = set(zf.namelist())

    assert "APPENDIX_INDEX.md" in names
    assert "evaluation.md" in names
    assert "figure_captions.md" in names
    assert "figure_descriptions.md" in names
    assert "table_notes.md" in names
    assert "results_pack.md" in names
    assert "figures/fig_01_dummy.pdf" in names
    assert "tables/table_01_dummy.csv" in names
