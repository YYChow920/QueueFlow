#!/usr/bin/env python3
from __future__ import annotations

import argparse
import re
import shutil
import sys
from datetime import datetime
from pathlib import Path


DEFAULT_SITE_CSS = """
:root {
    --bg: #0b1020;
    --panel: #101a33;
    --text: #e6e9f2;
    --muted: #b6bdd6;
    --border: rgba(255, 255, 255, 0.12);
    --link: #8ab4ff;
    --btn: #1a2a55;
    --btn-hover: #243a76;
}

@media (prefers-color-scheme: light) {
    :root {
        --bg: #ffffff;
        --panel: #f6f8fa;
        --text: #111827;
        --muted: #4b5563;
        --border: rgba(17, 24, 39, 0.12);
        --link: #0969da;
        --btn: #eef2ff;
        --btn-hover: #e0e7ff;
    }
}

* { box-sizing: border-box; }

body {
    margin: 0;
    background: var(--bg);
    color: var(--text);
    font-family: -apple-system, BlinkMacSystemFont, "Segoe UI", Roboto, Helvetica, Arial, sans-serif;
    line-height: 1.55;
}

main {
    max-width: 980px;
    margin: 0 auto;
    padding: 28px 18px 60px;
}

h1 { font-size: 30px; margin: 0 0 10px; }

h2 {
    font-size: 18px;
    margin: 26px 0 10px;
    padding-top: 6px;
    border-top: 1px solid var(--border);
}

p { margin: 10px 0; color: var(--muted); }

a { color: var(--link); text-decoration: none; }
a:hover { text-decoration: underline; }

.meta {
    display: flex;
    flex-wrap: wrap;
    gap: 8px 18px;
    color: var(--muted);
    font-size: 13px;
    margin: 8px 0 18px;
}

.panel {
    background: var(--panel);
    border: 1px solid var(--border);
    border-radius: 12px;
    padding: 16px;
}

.btnrow {
    display: flex;
    flex-wrap: wrap;
    gap: 10px;
    margin-top: 10px;
}

.btn {
    display: inline-block;
    padding: 10px 12px;
    border-radius: 10px;
    background: var(--btn);
    border: 1px solid var(--border);
    color: var(--text);
    font-weight: 600;
}

.btn:hover {
    background: var(--btn-hover);
    text-decoration: none;
}

.quicklinks ul {
    margin: 8px 0 0;
    padding-left: 18px;
}

code {
    font-family: ui-monospace, SFMono-Regular, Menlo, Monaco, Consolas, "Liberation Mono", "Courier New", monospace;
    background: rgba(127, 127, 127, 0.18);
    padding: 2px 6px;
    border-radius: 6px;
}

footer {
    margin-top: 26px;
    color: var(--muted);
    font-size: 13px;
}
""".lstrip()


def _html_escape(s: str) -> str:
    return (
        s.replace("&", "&amp;")
        .replace("<", "&lt;")
        .replace(">", "&gt;")
        .replace('"', "&quot;")
        .replace("'", "&#39;")
    )


def _md_inline_links_to_html(text: str) -> str:
    # Minimal conversion of inline Markdown links: [label](url)
    out: list[str] = []
    i = 0
    while i < len(text):
        if text[i] != "[":
            out.append(_html_escape(text[i]))
            i += 1
            continue

        j = text.find("]", i + 1)
        if j == -1 or j + 1 >= len(text) or text[j + 1] != "(":
            out.append(_html_escape(text[i]))
            i += 1
            continue

        k = text.find(")", j + 2)
        if k == -1:
            out.append(_html_escape(text[i]))
            i += 1
            continue

        label = text[i + 1 : j]
        href = text[j + 2 : k]
        out.append(f'<a href="{_html_escape(href)}">{_html_escape(label)}</a>')
        i = k + 1
    return "".join(out)


def _slugify_heading(text: str) -> str:
    t = text.strip().lower()
    t = re.sub(r"[^a-z0-9]+", "-", t)
    return t.strip("-") or "section"


def _strip_md_links(text: str) -> str:
    return re.sub(r"\[([^\]]+)\]\(([^)]+)\)", r"\1", text)


def _md_to_html_minimal(md: str, *, title: str, css_href: str = "assets/site.css") -> str:
    # Very small subset renderer (headings, unordered lists, code fences, paragraphs, links)
    lines = md.splitlines()
    body: list[str] = []
    in_ul = False
    in_code = False
    code_lines: list[str] = []

    def close_ul() -> None:
        nonlocal in_ul
        if in_ul:
            body.append("</ul>")
            in_ul = False

    def close_code() -> None:
        nonlocal in_code, code_lines
        if in_code:
            code_html = _html_escape("\n".join(code_lines))
            body.append(f"<pre><code>{code_html}</code></pre>")
            in_code = False
            code_lines = []

    for raw in lines:
        line = raw.rstrip("\n")
        if line.strip().startswith("```"):
            if in_code:
                close_code()
            else:
                close_ul()
                in_code = True
            continue

        if in_code:
            code_lines.append(line)
            continue

        if not line.strip():
            close_ul()
            continue

        if line.startswith("### "):
            close_ul()
            heading_raw = line[4:]
            heading_id = _slugify_heading(_strip_md_links(heading_raw))
            body.append(f"<h3 id=\"{_html_escape(heading_id)}\">{_md_inline_links_to_html(heading_raw)}</h3>")
            continue
        if line.startswith("## "):
            close_ul()
            heading_raw = line[3:]
            heading_id = _slugify_heading(_strip_md_links(heading_raw))
            body.append(f"<h2 id=\"{_html_escape(heading_id)}\">{_md_inline_links_to_html(heading_raw)}</h2>")
            continue
        if line.startswith("# "):
            close_ul()
            heading_raw = line[2:]
            heading_id = _slugify_heading(_strip_md_links(heading_raw))
            body.append(f"<h1 id=\"{_html_escape(heading_id)}\">{_md_inline_links_to_html(heading_raw)}</h1>")
            continue

        if line.lstrip().startswith("- "):
            if not in_ul:
                body.append("<ul>")
                in_ul = True
            item = line.lstrip()[2:]
            body.append(f"<li>{_md_inline_links_to_html(item)}</li>")
            continue

        close_ul()
        body.append(f"<p>{_md_inline_links_to_html(line)}</p>")

    close_ul()
    close_code()

    body_html = "\n".join(body)
    return (
        "<!doctype html>\n"
        "<html lang=\"en\">\n"
        "<head>\n"
        "  <meta charset=\"utf-8\">\n"
        "  <meta name=\"viewport\" content=\"width=device-width, initial-scale=1\">\n"
        f"  <title>{_html_escape(title)}</title>\n"
        f"  <link rel=\"stylesheet\" href=\"{_html_escape(css_href)}\">\n"
        "</head>\n"
        "<body>\n"
        "<main>\n"
        f"{body_html}\n"
        "</main>\n"
        "</body>\n"
        "</html>\n"
    )


def _extract_md_links(md: str) -> list[tuple[str, str]]:
    return [(m.group(1), m.group(2)) for m in re.finditer(r"\[([^\]]+)\]\(([^)]+)\)", md)]


def _has_mot17_section(md: str) -> bool:
    for line in md.splitlines():
        if line.startswith("#") and "mot17" in line.lower():
            return True
    return False


def _mot17_anchor_id(md: str) -> str | None:
    for line in md.splitlines():
        if not line.startswith("#"):
            continue
        if "mot17" not in line.lower():
            continue
        heading_text = line.lstrip("#").strip()
        return _slugify_heading(_strip_md_links(heading_text))
    return None


def _build_index_html(
    *,
    created_at: str,
    results_pack_md: str,
    has_demo_index: bool,
    appendix_available: bool,
    css_href: str,
) -> str:
    links = _extract_md_links(results_pack_md)
    figure_links: list[tuple[str, str]] = []
    table_links: list[tuple[str, str]] = []

    # 1) Markdown links: [label](href)
    for label, href in links:
        href_l = href.lower()
        if href_l.startswith("figures/") and (href_l.endswith(".pdf") or href_l.endswith(".png")):
            figure_links.append((label, href))
        if href_l.startswith("tables/") and (href_l.endswith(".csv") or href_l.endswith(".tex") or href_l.endswith(".md")):
            table_links.append((label, href))

    # 2) Plain bullet paths: '- figures/fig_01.pdf (and .png)'
    for raw in results_pack_md.splitlines():
        line = raw.strip()
        if not line.startswith("-"):
            continue
        m_fig = re.search(r"(figures/[A-Za-z0-9_\-\.]+\.(?:pdf|png))", line)
        if m_fig:
            href = m_fig.group(1)
            label = Path(href).name
            figure_links.append((label, href))
        m_tbl = re.search(r"(tables/[A-Za-z0-9_\-\.]+\.(?:csv|md|tex))", line)
        if m_tbl:
            href = m_tbl.group(1)
            label = Path(href).name
            table_links.append((label, href))

    # De-dup while preserving order
    def dedup(items: list[tuple[str, str]]) -> list[tuple[str, str]]:
        seen: set[str] = set()
        out: list[tuple[str, str]] = []
        for label, href in items:
            if href in seen:
                continue
            seen.add(href)
            out.append((label, href))
        return out

    figure_links = dedup(figure_links)
    table_links = dedup(table_links)

    top_figs = figure_links[:5]
    top_tables = table_links[:5]

    demo_btn = (
        '<a class="btn" href="demo_index.html">Demo Index</a>'
        if has_demo_index
        else '<span class="btn" aria-disabled="true" style="opacity:.55">Demo Index (not found)</span>'
    )

    appendix_btns = (
        '<a class="btn" href="appendix_index.html">Appendix (read online)</a>'
        '<a class="btn" href="downloads/appendix_pack.zip">Download Appendix ZIP</a>'
        if appendix_available
        else '<span class="btn" aria-disabled="true" style="opacity:.55">Appendix (not available)</span>'
    )

    mot_anchor = _mot17_anchor_id(results_pack_md)
    mot_btn = (
        f'<a class="btn" href="results_pack.html#{_html_escape(mot_anchor)}">MOT17 Benchmarks</a>'
        if mot_anchor
        else ""
    )

    quick_fig_items = "\n".join(
        f'<li><a href="{_html_escape(href)}">{_html_escape(label)}</a></li>' for label, href in top_figs
    )
    quick_table_items = "\n".join(
        f'<li><a href="{_html_escape(href)}">{_html_escape(label)}</a></li>' for label, href in top_tables
    )

    return (
        "<!doctype html>\n"
        "<html lang=\"en\">\n"
        "<head>\n"
        "  <meta charset=\"utf-8\">\n"
        "  <meta name=\"viewport\" content=\"width=device-width, initial-scale=1\">\n"
        "  <title>QueueFlow Demo</title>\n"
        f"  <link rel=\"stylesheet\" href=\"{_html_escape(css_href)}\">\n"
        "</head>\n"
        "<body>\n"
        "<main>\n"
        "  <h1>QueueFlow Demo Site</h1>\n"
        "  <div class=\"meta\">\n"
        f"    <div><strong>Build</strong>: {_html_escape(created_at)}</div>\n"
        "    <div><strong>Privacy</strong>: derived outputs only</div>\n"
        "  </div>\n"
        "\n"
        "  <div class=\"panel\">\n"
        "    <p><strong>What is QueueFlow?</strong> QueueFlow converts queue-region videos into time-binned metrics (occupancy, inflow/outflow, speed, stagnation) and produces thesis-ready figures/tables from derived artefacts.</p>\n"
        "    <div class=\"btnrow\">\n"
        "      <a class=\"btn\" href=\"results_pack.html\">Results Pack</a>\n"
        f"      {appendix_btns}\n"
        f"      {demo_btn}\n"
        f"      {mot_btn}\n"
        "    </div>\n"
        "  </div>\n"
        "\n"
        "  <section class=\"quicklinks\">\n"
        "    <h2>Quick links</h2>\n"
        "    <div class=\"panel\">\n"
        "      <p>Top figures and tables (relative links).</p>\n"
        "      <h3>Figures</h3>\n"
        f"      <ul>\n{quick_fig_items}\n      </ul>\n"
        "      <h3>Tables</h3>\n"
        f"      <ul>\n{quick_table_items}\n      </ul>\n"
        "    </div>\n"
        "  </section>\n"
        "\n"
        "  <footer>Generated by QueueFlow scripts/29_build_pages_site.py</footer>\n"
        "</main>\n"
        "</body>\n"
        "</html>\n"
    )


def _repo_root() -> Path:
    return Path(__file__).resolve().parents[1]


def _find_latest_dir_with_file(base_dir: Path, glob_pattern: str, required_rel: str) -> Path | None:
    candidates: list[Path] = []
    for p in base_dir.glob(glob_pattern):
        if not p.is_dir():
            continue
        if (p / required_rel).exists():
            candidates.append(p)
    if not candidates:
        return None
    candidates.sort(key=lambda d: d.stat().st_mtime, reverse=True)
    return candidates[0]


def _find_latest_file(base_dir: Path, glob_pattern: str) -> Path | None:
    files = [p for p in base_dir.glob(glob_pattern) if p.is_file()]
    if not files:
        return None
    files.sort(key=lambda p: p.stat().st_mtime, reverse=True)
    return files[0]


def _ensure_empty_dir(path: Path) -> None:
    path.mkdir(parents=True, exist_ok=True)
    for child in path.iterdir():
        if child.is_dir() and child.name == "assets":
            continue
        if child.is_dir():
            shutil.rmtree(child)
        else:
            child.unlink()


def _copy_tree(src: Path, dst: Path) -> None:
    if not src.exists():
        return
    shutil.copytree(src, dst, dirs_exist_ok=True)


def _write_text(path: Path, text: str) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(text, encoding="utf-8")


def _rewrite_pack_paths_for_site(md: str) -> str:
    # docs/thesis outputs often reference repo-relative paths under data/processed/thesis_results/<ts>/...
    # For Pages, we copy figures/ and tables/ into the site root. Rewrite links so they resolve.
    md = re.sub(r"data/processed/thesis_results/[^/]+/figures/", "figures/", md)
    md = re.sub(r"data/processed/thesis_results/[^/]+/tables/", "tables/", md)
    return md


def _build_appendix_index_html(*, thesis_dir: Path, css_href: str, appendix_zip_present: bool) -> str | None:
    evaluation = thesis_dir / "evaluation.md"
    captions = thesis_dir / "figure_captions.md"
    descriptions = thesis_dir / "figure_descriptions.md"
    table_notes = thesis_dir / "table_notes.md"

    if not evaluation.exists():
        return None

    parts: list[str] = []
    parts.append("# Appendix (Online)\n")
    parts.append("This page is generated from thesis write-up outputs and links to derived artefacts only.\n")
    parts.append("\n## Links\n")
    parts.append("- [Results Pack](results_pack.html)\n")
    if appendix_zip_present:
        parts.append("- [Download Appendix ZIP](downloads/appendix_pack.zip)\n")
    else:
        parts.append("- Appendix ZIP: not available (run write-up + pack)\n")

    parts.append("\n## Evaluation\n")
    parts.append(_rewrite_pack_paths_for_site(evaluation.read_text(encoding="utf-8")))

    if captions.exists():
        parts.append("\n## Figure Captions\n")
        parts.append(_rewrite_pack_paths_for_site(captions.read_text(encoding="utf-8")))
    if descriptions.exists():
        parts.append("\n## Figure Descriptions\n")
        parts.append(_rewrite_pack_paths_for_site(descriptions.read_text(encoding="utf-8")))
    if table_notes.exists():
        parts.append("\n## Table Notes\n")
        parts.append(_rewrite_pack_paths_for_site(table_notes.read_text(encoding="utf-8")))

    md = "\n".join(parts).strip() + "\n"
    return _md_to_html_minimal(md, title="QueueFlow - Appendix", css_href=css_href)


def parse_args(argv: list[str] | None) -> argparse.Namespace:
    p = argparse.ArgumentParser(description="Build GitHub Pages demo site from latest results pack + demo index")
    p.add_argument(
        "--thesis_results_root",
        default="data/processed/thesis_results",
        help="Root folder containing thesis results packs (default: data/processed/thesis_results)",
    )
    p.add_argument(
        "--batch_runs_root",
        default="data/processed/batch_runs",
        help="Root folder containing batch runs (default: data/processed/batch_runs)",
    )
    p.add_argument(
        "--site_dir",
        default="docs/site",
        help="Output site directory (default: docs/site)",
    )
    p.add_argument(
        "--thesis_dir",
        default="docs/thesis",
        help="Directory containing thesis write-up outputs for appendix_index.html (default: docs/thesis)",
    )
    p.add_argument(
        "--appendix_root",
        default="data/processed/thesis_appendix_pack",
        help="Root folder containing appendix pack zips (default: data/processed/thesis_appendix_pack)",
    )
    return p.parse_args(argv)


def main(argv: list[str] | None = None) -> int:
    args = parse_args(argv)
    repo_root = _repo_root()

    thesis_root = (repo_root / args.thesis_results_root).resolve()
    batch_root = (repo_root / args.batch_runs_root).resolve()
    site_dir = (repo_root / args.site_dir).resolve()
    thesis_dir = (repo_root / args.thesis_dir).resolve()
    appendix_root = (repo_root / args.appendix_root).resolve()

    latest_pack = _find_latest_dir_with_file(thesis_root, "*", "results_pack.md") if thesis_root.exists() else None
    if latest_pack is None:
        print("[QueueFlow] No thesis results pack found under:")
        print(f"  {thesis_root}")
        print("Run first:")
        print("  python scripts/28_build_thesis_results_pack.py")
        return 2

    latest_demo_index = None
    if batch_root.exists():
        latest_demo_index = _find_latest_file(batch_root, "**/demo_index.md")

    _ensure_empty_dir(site_dir)

    # Ensure CSS exists (prefer committed template if present).
    css_template = repo_root / "docs/site/assets/site.css"
    css_text = DEFAULT_SITE_CSS
    if css_template.exists():
        try:
            css_text = css_template.read_text(encoding="utf-8")
        except OSError:
            pass
    _write_text(site_dir / "assets/site.css", css_text)

    # Copy pack into site root so relative links in results_pack.md (figures/..., tables/...) work.
    shutil.copy2(latest_pack / "results_pack.md", site_dir / "results_pack.md")
    _copy_tree(latest_pack / "figures", site_dir / "figures")
    _copy_tree(latest_pack / "tables", site_dir / "tables")

    if latest_demo_index is not None:
        shutil.copy2(latest_demo_index, site_dir / "demo_index.md")

    # Optional: copy latest appendix zip to a stable download name.
    latest_appendix_zip = _find_latest_file(appendix_root, "*.zip") if appendix_root.exists() else None
    appendix_zip_present = latest_appendix_zip is not None
    if latest_appendix_zip is not None:
        downloads_dir = site_dir / "downloads"
        downloads_dir.mkdir(parents=True, exist_ok=True)
        shutil.copy2(latest_appendix_zip, downloads_dir / "appendix_pack.zip")

    # Render minimal HTML for Pages.
    results_pack_md = (site_dir / "results_pack.md").read_text(encoding="utf-8")
    _write_text(
        site_dir / "results_pack.html",
        _md_to_html_minimal(results_pack_md, title="QueueFlow - Results Pack", css_href="assets/site.css"),
    )

    if (site_dir / "demo_index.md").exists():
        demo_md = (site_dir / "demo_index.md").read_text(encoding="utf-8")
        _write_text(
            site_dir / "demo_index.html",
            _md_to_html_minimal(demo_md, title="QueueFlow - Demo Index", css_href="assets/site.css"),
        )

    appendix_html = _build_appendix_index_html(
        thesis_dir=thesis_dir,
        css_href="assets/site.css",
        appendix_zip_present=appendix_zip_present,
    )
    if appendix_html is not None:
        _write_text(site_dir / "appendix_index.html", appendix_html)

    created_at = datetime.now().isoformat()
    pack_rel = latest_pack.relative_to(repo_root) if latest_pack.is_relative_to(repo_root) else latest_pack

    lines: list[str] = []
    lines.append("# QueueFlow Demo Site\n\n")
    lines.append(f"- created_at: {created_at}\n")
    lines.append(f"- source_results_pack: {pack_rel}\n\n")
    lines.append("## Links\n")
    if latest_demo_index is not None:
        lines.append("- [Demo index](demo_index.html)\n")
    else:
        lines.append("- Demo index: not available (no demo_index.md found)\n")
    lines.append("- [Thesis results pack](results_pack.html)\n")

    index_md = "".join(lines)
    _write_text(site_dir / "index.md", index_md)
    _write_text(
        site_dir / "index.html",
        _build_index_html(
            created_at=created_at,
            results_pack_md=results_pack_md,
            has_demo_index=(site_dir / "demo_index.html").exists(),
            appendix_available=(appendix_zip_present and (site_dir / "appendix_index.html").exists()),
            css_href="assets/site.css",
        ),
    )
    _write_text(site_dir / ".nojekyll", "")

    must_exist = [site_dir / "index.html", site_dir / "results_pack.html", site_dir / "assets/site.css"]
    missing = [p for p in must_exist if not p.exists() or p.stat().st_size <= 0]
    if missing:
        print("[QueueFlow] ERROR: missing site outputs:")
        for p in missing:
            print(f"- {p}")
        return 2

    print("[QueueFlow] Pages site written to:")
    print(str(site_dir))
    return 0


if __name__ == "__main__":
    raise SystemExit(main(sys.argv[1:]))
