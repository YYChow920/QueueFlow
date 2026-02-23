# Appendix Pack (folder + ZIP; optional DOCX/PDF)

This appendix pack bundles the latest thesis-ready evaluation write-up and the derived figures/tables from the latest thesis results pack into a single shareable folder, plus an optional `.zip`.

## What’s included

Always (no external dependencies):
- `evaluation.md`
- `figure_captions.md`
- `figure_descriptions.md`
- `table_notes.md`
- `results_pack.md` (copied for provenance)
- `figures/` (copied from the thesis results pack)
- `tables/` (copied from the thesis results pack)
- `APPENDIX_INDEX.md` (links to the above, using relative paths)
- `<out_dir>.zip` (a zip of the folder pack)

Optional (requires Pandoc):
- `evaluation.docx`
- `evaluation.pdf` (typically also requires a LaTeX PDF engine such as `xelatex`)

## Generate

Recommended (always works; no Pandoc required):

```bash
python scripts/30_generate_evaluation_writeup.py
python scripts/31_build_appendix_pack.py --docx=off --pdf=off
```

Let the script auto-detect Pandoc/LaTeX (skips gracefully if missing):

```bash
python scripts/31_build_appendix_pack.py
```

Force DOCX only (fail if Pandoc missing):

```bash
python scripts/31_build_appendix_pack.py --docx=on --pdf=off
```

Force PDF with a specific engine:

```bash
python scripts/31_build_appendix_pack.py --pdf=on --pdf_engine=xelatex
```

## Output location

By default the pack is written to:
- `data/processed/thesis_appendix_pack/<timestamp>/`
- `data/processed/thesis_appendix_pack/<timestamp>.zip`

All links in `APPENDIX_INDEX.md` are relative and the pack contains derived artefacts only.
