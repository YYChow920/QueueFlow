from __future__ import annotations

import subprocess
import sys
from pathlib import Path


def test_generate_evaluation_writeup_smoke(tmp_path: Path) -> None:
    repo_root = tmp_path

    results_dir = repo_root / "data/processed/thesis_results/20250101_000000"
    (results_dir / "figures").mkdir(parents=True, exist_ok=True)
    (results_dir / "tables").mkdir(parents=True, exist_ok=True)

    # Fake figures (only filenames matter for generator; PDFs are referenced in LaTeX snippet)
    (results_dir / "figures/fig_01_occupancy_timeseries.pdf").write_bytes(b"%PDF-1.4\n")
    (results_dir / "figures/fig_02_latency_breakdown.pdf").write_bytes(b"%PDF-1.4\n")

    # Fake tables
    (results_dir / "tables/table_latency_summary.csv").write_text(
        "latency_p50_ms,latency_p95_ms\n10,25\n12,30\n",
        encoding="utf-8",
    )
    (results_dir / "tables/table_clip_summary.csv").write_text(
        "clip_id,occupancy_mean,occupancy_max\na,5,12\nb,6,15\n",
        encoding="utf-8",
    )

    (results_dir / "results_pack.md").write_text(
        """
# Thesis Results Pack

## Figures
- figures/fig_01_occupancy_timeseries.pdf (and .png)
- figures/fig_02_latency_breakdown.pdf (and .png)

## Tables
- tables/table_latency_summary.csv + .md + .tex
- tables/table_clip_summary.csv + .md + .tex
""".lstrip(),
        encoding="utf-8",
    )

    out_dir = repo_root / "docs/thesis"

    script = Path(__file__).resolve().parents[1] / "scripts/30_generate_evaluation_writeup.py"

    result = subprocess.run(
        [
            sys.executable,
            str(script),
            "--results_dir",
            str(results_dir),
            "--out_dir",
            str(out_dir),
        ],
        check=False,
        capture_output=True,
        text=True,
        cwd=str(repo_root),
    )
    assert result.returncode == 0, result.stdout + "\n" + result.stderr

    evaluation = out_dir / "evaluation.md"
    captions = out_dir / "figure_captions.md"
    descriptions = out_dir / "figure_descriptions.md"
    table_notes = out_dir / "table_notes.md"
    tex = out_dir / "evaluation.tex_snippet"

    for p in [evaluation, captions, descriptions, table_notes, tex]:
        assert p.exists()
        assert p.stat().st_size > 0

    evaluation_text = evaluation.read_text(encoding="utf-8")
    assert "## Evaluation Setup" in evaluation_text

    captions_text = captions.read_text(encoding="utf-8")
    assert "## Fig. 1." in captions_text
    assert "## Fig. 2." in captions_text

    table_notes_text = table_notes.read_text(encoding="utf-8")
    assert "# Table Notes" in table_notes_text
    assert "table_latency_summary.csv" in table_notes_text
    assert "table_clip_summary.csv" in table_notes_text

    # Sanity: should not leak absolute tmp paths
    assert str(tmp_path) not in evaluation_text
    assert str(tmp_path) not in captions_text
    assert str(tmp_path) not in table_notes_text
