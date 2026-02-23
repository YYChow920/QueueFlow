from __future__ import annotations

import argparse
import csv
from pathlib import Path


START_MARKER = "<!-- LOG_SHEET_TABLE_START -->"
END_MARKER = "<!-- LOG_SHEET_TABLE_END -->"


def _read_csv_rows(csv_path: Path) -> list[dict[str, str | None]]:
    with csv_path.open("r", encoding="utf-8", newline="") as f:
        reader = csv.DictReader(f)
        return list(reader)


def _md_escape(text: str | None) -> str:
    if not text:
        return ""
    return text.replace("|", "\\|").replace("\n", "<br>")


def _to_markdown_table(rows: list[dict[str, str | None]], columns: list[str]) -> str:
    header = "| " + " | ".join(columns) + " |"
    sep = "| " + " | ".join(["---"] * len(columns)) + " |"
    lines = [header, sep]
    for r in rows:
        lines.append("| " + " | ".join(_md_escape(r.get(c, "")) for c in columns) + " |")
    return "\n".join(lines) + "\n"


def _replace_between_markers(text: str, replacement: str) -> str:
    if START_MARKER not in text or END_MARKER not in text:
        # Append markers if missing
        if not text.endswith("\n"):
            text += "\n"
        text += f"\n{START_MARKER}\n{END_MARKER}\n"

    start = text.index(START_MARKER) + len(START_MARKER)
    end = text.index(END_MARKER)
    return text[:start] + "\n\n" + replacement + "\n" + text[end:]


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--csv", default="docs/log_sheet.csv")
    parser.add_argument("--md", default="docs/log_sheet.md")
    args = parser.parse_args()

    repo_root = Path(__file__).resolve().parents[1]
    csv_path = (repo_root / args.csv).resolve()
    md_path = (repo_root / args.md).resolve()

    rows = _read_csv_rows(csv_path)
    # Keep the table compact/readable (action_plan schema)
    columns = [
        "date",
        "task_id",
        "task_name",
        "status",
        "artefacts",
        "tests_run",
        "issues_risks",
        "next_actions",
    ]

    table = _to_markdown_table(rows, columns)

    md_text = md_path.read_text(encoding="utf-8") if md_path.exists() else "# Log Sheet\n\n"
    md_text = _replace_between_markers(md_text, table)
    md_path.write_text(md_text, encoding="utf-8")
    print(f"[QueueFlow] Rendered log sheet markdown: {md_path}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
