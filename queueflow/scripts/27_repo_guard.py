#!/usr/bin/env python3
"""QueueFlow repo leak guardrails.

Must-have checks:
- Tracked files: block if any tracked paths match forbidden private-pack patterns.
- Staged files: block if any staged paths match forbidden private-pack patterns.

Exit codes:
- 0: OK
- 2: tracked violations
- 3: staged violations
- 1: unexpected error (e.g., not a git repo)

This script is intentionally dependency-free.
"""

from __future__ import annotations

import argparse
import fnmatch
import os
import subprocess
import sys
from dataclasses import dataclass
from pathlib import Path
from typing import Iterable, Sequence


EXPLICIT_FORBIDDEN_PATTERNS: tuple[str, ...] = (
    "docs/handheld_manifest_*.csv",
    "configs/handheld_real/**",
    "data/raw_videos/oceanpark_real/**",
    "data/raw_videos/handheld_*",
)

GITIGNORE_PRIVATE_KEYWORDS: tuple[str, ...] = (
    "handheld",
    "oceanpark_real",
)


@dataclass(frozen=True)
class GuardResult:
    tracked_violations: tuple[str, ...]
    staged_violations: tuple[str, ...]


def _decode_nul_sep(output: bytes) -> list[str]:
    if not output:
        return []
    parts = output.split(b"\0")
    if parts and parts[-1] == b"":
        parts = parts[:-1]
    return [p.decode("utf-8", errors="replace") for p in parts]


def _run_git(repo_root: Path, args: Sequence[str]) -> list[str]:
    completed = subprocess.run(
        ["git", *args],
        cwd=str(repo_root),
        check=False,
        stdout=subprocess.PIPE,
        stderr=subprocess.PIPE,
    )
    if completed.returncode != 0:
        stderr = completed.stderr.decode("utf-8", errors="replace").strip()
        raise RuntimeError(f"git {' '.join(args)} failed: {stderr or 'unknown error'}")
    return _decode_nul_sep(completed.stdout)


def _git_toplevel(cwd: Path) -> Path:
    completed = subprocess.run(
        ["git", "rev-parse", "--show-toplevel"],
        cwd=str(cwd),
        check=False,
        stdout=subprocess.PIPE,
        stderr=subprocess.PIPE,
        text=True,
    )
    if completed.returncode != 0:
        raise RuntimeError(
            "Not a git repository (or git not available). Run this inside the repo."
        )
    return Path(completed.stdout.strip())


def _project_prefix(repo_root: Path) -> str:
    """Return a prefix like 'queueflow/' if git root is one directory above project root.

    The guard patterns are expressed relative to the QueueFlow project root (the folder
    that contains 'scripts/', 'docs/', 'configs/', 'data/'). In this repo layout,
    that directory is typically 'queueflow/' under the git root.
    """

    project_root = Path(__file__).resolve().parents[1]
    try:
        rel = project_root.relative_to(repo_root)
    except ValueError:
        return ""

    rel_str = rel.as_posix().strip("/")
    return f"{rel_str}/" if rel_str else ""


def _normalize_git_path(git_path: str, project_prefix: str) -> str:
    p = git_path.replace("\\", "/")
    if project_prefix and p.startswith(project_prefix):
        p = p[len(project_prefix) :]
    return p.lstrip("/")


def _normalize_pattern(pattern: str) -> str:
    p = pattern.strip().replace("\\", "/")
    p = p.lstrip("/")

    # We only handle a subset of gitignore semantics; this is enough for
    # path-based guardrails.
    if p.endswith("/"):
        p = p + "**"
    return p


def _path_matches_any(path: str, patterns: Sequence[str]) -> bool:
    for pattern in patterns:
        if fnmatch.fnmatch(path, pattern):
            return True
    return False


def derive_forbidden_patterns_from_gitignore(
    project_root: Path, repo_root: Path
) -> list[str]:
    """Derive additional forbidden patterns from .gitignore.

    Only patterns containing private-pack keywords (handheld/oceanpark_real) are
    considered, to avoid blocking unrelated ignores (e.g., __pycache__).
    """

    candidates: list[Path] = []
    # Prefer project-root .gitignore; also consider repo-root .gitignore if present.
    candidates.append(project_root / ".gitignore")
    if repo_root != project_root:
        candidates.append(repo_root / ".gitignore")

    patterns: list[str] = []
    for gitignore_path in candidates:
        if not gitignore_path.exists():
            continue
        for raw_line in gitignore_path.read_text(encoding="utf-8").splitlines():
            line = raw_line.strip()
            if not line or line.startswith("#"):
                continue
            if line.startswith("!"):
                # Negation patterns are ignored for the guard.
                continue

            lower = line.lower()
            if not any(k in lower for k in GITIGNORE_PRIVATE_KEYWORDS):
                continue

            patterns.append(_normalize_pattern(line))

    # De-duplicate while preserving order.
    seen: set[str] = set()
    out: list[str] = []
    for p in patterns:
        if p not in seen:
            seen.add(p)
            out.append(p)
    return out


def find_violations(
    git_paths: Iterable[str],
    *,
    project_prefix: str,
    forbidden_patterns: Sequence[str],
) -> list[str]:
    violations: list[str] = []
    for git_path in git_paths:
        normalized = _normalize_git_path(git_path, project_prefix)
        if _path_matches_any(normalized, forbidden_patterns):
            violations.append(git_path)
    return violations


def run_guard(
    *,
    mode: str,
    tracked_paths: Sequence[str],
    staged_paths: Sequence[str],
    forbidden_patterns: Sequence[str],
    project_prefix: str,
) -> tuple[int, str]:
    tracked_violations: list[str] = []
    staged_violations: list[str] = []

    if mode in {"tracked", "both"}:
        tracked_violations = find_violations(
            tracked_paths,
            project_prefix=project_prefix,
            forbidden_patterns=forbidden_patterns,
        )

    if mode in {"staged", "both"}:
        staged_violations = find_violations(
            staged_paths,
            project_prefix=project_prefix,
            forbidden_patterns=forbidden_patterns,
        )

    lines: list[str] = []
    if tracked_violations:
        lines.append("[Repo Guard] BLOCKED: forbidden TRACKED paths detected")
        for p in tracked_violations:
            lines.append(f"- {p}")
        lines.append("")
        lines.append("Remediation:")
        lines.append("- Use `git rm --cached <path>` to untrack (keeps the file locally)")
        lines.append("- Reminder: `.gitignore` will NOT untrack files that are already tracked")

    if staged_violations:
        if lines:
            lines.append("")
        lines.append("[Repo Guard] BLOCKED: forbidden STAGED paths detected")
        lines.append("These staged files triggered the block:")
        for p in staged_violations:
            lines.append(f"- {p}")

    if staged_violations:
        return 3, "\n".join(lines) + "\n"
    if tracked_violations:
        return 2, "\n".join(lines) + "\n"
    return 0, "[Repo Guard] OK\n"


def build_forbidden_patterns(project_root: Path, repo_root: Path) -> list[str]:
    derived = derive_forbidden_patterns_from_gitignore(project_root, repo_root)
    patterns = [_normalize_pattern(p) for p in EXPLICIT_FORBIDDEN_PATTERNS]
    patterns.extend(derived)

    # De-duplicate.
    seen: set[str] = set()
    out: list[str] = []
    for p in patterns:
        if p not in seen:
            seen.add(p)
            out.append(p)
    return out


def parse_args(argv: Sequence[str]) -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="QueueFlow repo leak guardrails")
    parser.add_argument(
        "--mode",
        choices=("tracked", "staged", "both"),
        default="both",
        help="Which guard to run.",
    )
    return parser.parse_args(argv)


def main(argv: Sequence[str] | None = None) -> int:
    ns = parse_args(list(argv) if argv is not None else sys.argv[1:])

    try:
        cwd = Path.cwd()
        repo_root = _git_toplevel(cwd)
        project_root = Path(__file__).resolve().parents[1]
        project_prefix = _project_prefix(repo_root)

        forbidden_patterns = build_forbidden_patterns(project_root, repo_root)

        tracked_paths: list[str] = []
        staged_paths: list[str] = []
        if ns.mode in {"tracked", "both"}:
            tracked_paths = _run_git(repo_root, ["ls-files", "-z"])
        if ns.mode in {"staged", "both"}:
            staged_paths = _run_git(repo_root, ["diff", "--cached", "--name-only", "-z"])

        code, msg = run_guard(
            mode=ns.mode,
            tracked_paths=tracked_paths,
            staged_paths=staged_paths,
            forbidden_patterns=forbidden_patterns,
            project_prefix=project_prefix,
        )
        sys.stdout.write(msg)
        return code
    except Exception as e:
        sys.stderr.write(f"[Repo Guard] ERROR: {e}\n")
        return 1


if __name__ == "__main__":
    raise SystemExit(main())
