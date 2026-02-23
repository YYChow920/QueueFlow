from __future__ import annotations

import importlib.util
from pathlib import Path
import sys

import pytest


def _load_repo_guard_module():
    script_path = Path(__file__).resolve().parents[1] / "scripts" / "27_repo_guard.py"
    spec = importlib.util.spec_from_file_location("queueflow_repo_guard", script_path)
    assert spec is not None and spec.loader is not None
    module = importlib.util.module_from_spec(spec)
    sys.modules[spec.name] = module
    spec.loader.exec_module(module)
    return module


_repo_guard = _load_repo_guard_module()
EXPLICIT_FORBIDDEN_PATTERNS = _repo_guard.EXPLICIT_FORBIDDEN_PATTERNS
derive_forbidden_patterns_from_gitignore = _repo_guard.derive_forbidden_patterns_from_gitignore
run_guard = _repo_guard.run_guard


def _normalize_patterns(patterns: list[str]) -> list[str]:
    # Tests operate on patterns already normalized by the script.
    # Keep it simple by using the same function path via derive+explicit.
    return patterns


def test_guard_allows_normal_paths() -> None:
    forbidden_patterns = _normalize_patterns(list(EXPLICIT_FORBIDDEN_PATTERNS))

    code, msg = run_guard(
        mode="both",
        tracked_paths=[
            "docs/log_sheet.csv",
            "configs/demo_voa_queue.yaml",
            "data/raw_videos/oceanpark_cam1.mp4",
        ],
        staged_paths=[],
        forbidden_patterns=forbidden_patterns,
        project_prefix="",
    )

    assert code == 0
    assert "OK" in msg


@pytest.mark.parametrize(
    "path",
    [
        "docs/handheld_manifest_pack1.csv",
        "configs/handheld_real/pack1/clip_a.yaml",
        "data/raw_videos/oceanpark_real/clip01.mp4",
        "data/raw_videos/handheld_test.mp4",
    ],
)
def test_guard_blocks_forbidden_tracked(path: str) -> None:
    forbidden_patterns = _normalize_patterns(list(EXPLICIT_FORBIDDEN_PATTERNS))

    code, msg = run_guard(
        mode="tracked",
        tracked_paths=[path],
        staged_paths=[],
        forbidden_patterns=forbidden_patterns,
        project_prefix="",
    )

    assert code == 2
    assert "TRACKED" in msg
    assert "git rm --cached" in msg


def test_guard_blocks_forbidden_staged_and_lists_files() -> None:
    forbidden_patterns = _normalize_patterns(list(EXPLICIT_FORBIDDEN_PATTERNS))
    staged = ["docs/handheld_manifest_pack2.csv", "README.md"]

    code, msg = run_guard(
        mode="staged",
        tracked_paths=[],
        staged_paths=staged,
        forbidden_patterns=forbidden_patterns,
        project_prefix="",
    )

    assert code == 3
    assert "STAGED" in msg
    assert "These staged files triggered the block" in msg
    assert "docs/handheld_manifest_pack2.csv" in msg
    assert "README.md" not in msg


def test_guard_both_prefers_staged_exit_code() -> None:
    forbidden_patterns = _normalize_patterns(list(EXPLICIT_FORBIDDEN_PATTERNS))

    code, msg = run_guard(
        mode="both",
        tracked_paths=["configs/handheld_real/pack1/clip_a.yaml"],
        staged_paths=["docs/handheld_manifest_pack3.csv"],
        forbidden_patterns=forbidden_patterns,
        project_prefix="",
    )

    assert code == 3
    assert "TRACKED" in msg
    assert "STAGED" in msg


def test_derive_patterns_from_gitignore_scoped_to_private_keywords(tmp_path: Path) -> None:
    project_root = tmp_path
    repo_root = tmp_path

    (project_root / ".gitignore").write_text(
        "\n".join(
            [
                "# comment",
                "__pycache__/",
                "data/processed/handheld_real/",
                "docs/handheld_manifest*.csv",
                "data/raw_videos/oceanpark_real/",
            ]
        ),
        encoding="utf-8",
    )

    derived = derive_forbidden_patterns_from_gitignore(project_root, repo_root)

    # Should include private-keyword lines and exclude unrelated ones.
    assert any("handheld_real" in p for p in derived)
    assert any("handheld_manifest" in p for p in derived)
    assert any("oceanpark_real" in p for p in derived)
    assert not any("__pycache__" in p for p in derived)
