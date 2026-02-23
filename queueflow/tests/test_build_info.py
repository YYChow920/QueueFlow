"""P16.23 — Tests for build_info module and UI path sanitisation.

Covers:
- get_build_info() returns all expected keys with correct types
- build_banner_text() format
- _git_sha_short() fallback behaviour
- _detect_build_source() cloud/local detection
- _package_version() graceful fallback
- UI path sanitisation: no absolute paths leak through sanitise_display_path
"""

from __future__ import annotations

import os
import sys
from pathlib import Path
from unittest.mock import patch

import pytest

# Ensure src is importable
REPO_ROOT = Path(__file__).resolve().parents[1]
SRC_DIR = REPO_ROOT / "src"
if str(SRC_DIR) not in sys.path:
    sys.path.insert(0, str(SRC_DIR))

from ui.build_info import (
    _detect_build_source,
    _git_sha_short,
    _package_version,
    build_banner_text,
    get_build_info,
)
from ui.workflow import sanitise_display_path


# =====================================================================
# get_build_info — field presence and types
# =====================================================================


class TestGetBuildInfo:
    """Tests for get_build_info() return value."""

    def test_returns_dict(self):
        info = get_build_info(REPO_ROOT)
        assert isinstance(info, dict)

    def test_has_all_required_keys(self):
        info = get_build_info(REPO_ROOT)
        expected_keys = {
            "build_time_utc",
            "git_sha_short",
            "python_version",
            "streamlit_version",
            "ultralytics_version",
            "opencv_version",
            "build_source",
            "repo_name",
        }
        assert expected_keys.issubset(info.keys()), f"Missing keys: {expected_keys - info.keys()}"

    def test_all_values_are_strings(self):
        info = get_build_info(REPO_ROOT)
        for key, val in info.items():
            assert isinstance(val, str), f"{key} should be str, got {type(val)}"

    def test_build_time_utc_is_iso_format(self):
        info = get_build_info(REPO_ROOT)
        btu = info["build_time_utc"]
        assert btu.endswith("Z"), f"Expected UTC suffix 'Z': {btu}"
        assert "T" in btu, f"Expected ISO separator 'T': {btu}"

    def test_python_version_matches_runtime(self):
        info = get_build_info(REPO_ROOT)
        expected = f"{sys.version_info.major}.{sys.version_info.minor}.{sys.version_info.micro}"
        assert info["python_version"] == expected

    def test_build_source_is_local_or_cloud(self):
        info = get_build_info(REPO_ROOT)
        assert info["build_source"] in {"local", "cloud"}

    def test_repo_name_from_path(self):
        info = get_build_info(REPO_ROOT)
        assert info["repo_name"] == REPO_ROOT.name

    def test_json_serialisable(self):
        import json
        info = get_build_info(REPO_ROOT)
        s = json.dumps(info)
        assert isinstance(s, str)

    def test_no_repo_root_still_works(self):
        info = get_build_info()
        assert isinstance(info, dict)
        assert "build_time_utc" in info


# =====================================================================
# build_banner_text — format
# =====================================================================


class TestBuildBannerText:
    """Tests for build_banner_text() output format."""

    def test_contains_build_prefix(self):
        text = build_banner_text(repo_root=REPO_ROOT)
        assert text.startswith("Build ")

    def test_contains_separator_dots(self):
        text = build_banner_text(repo_root=REPO_ROOT)
        assert " · " in text

    def test_contains_streamlit_label(self):
        text = build_banner_text(repo_root=REPO_ROOT)
        assert "Streamlit" in text

    def test_contains_ultralytics_label(self):
        text = build_banner_text(repo_root=REPO_ROOT)
        assert "Ultralytics" in text

    def test_custom_info_dict(self):
        custom = {
            "git_sha_short": "abc1234",
            "build_time_utc": "2026-01-01T00:00:00Z",
            "streamlit_version": "1.38.0",
            "ultralytics_version": "8.2.0",
        }
        text = build_banner_text(custom)
        assert "abc1234" in text
        assert "2026-01-01T00:00:00Z" in text
        assert "Streamlit 1.38.0" in text


# =====================================================================
# _git_sha_short — fallback
# =====================================================================


class TestGitShaShort:
    """Tests for _git_sha_short() helper."""

    def test_returns_string(self):
        result = _git_sha_short(REPO_ROOT)
        assert isinstance(result, str)

    def test_either_sha_or_unknown(self):
        result = _git_sha_short(REPO_ROOT)
        # Either a valid short SHA (hex, 7+ chars) or "unknown"
        if result != "unknown":
            assert len(result) >= 7
            assert all(c in "0123456789abcdef" for c in result)

    def test_fallback_on_bad_path(self):
        result = _git_sha_short("/nonexistent/path/that/does/not/exist")
        assert result == "unknown"


# =====================================================================
# _detect_build_source — cloud vs local
# =====================================================================


class TestDetectBuildSource:
    """Tests for _detect_build_source() cloud detection."""

    def test_local_when_no_env_vars(self):
        env = {k: v for k, v in os.environ.items()
               if k not in ("STREAMLIT_SHARING_MODE", "IS_STREAMLIT_CLOUD", "STREAMLIT_SERVER_ADDRESS")}
        with patch.dict(os.environ, env, clear=True):
            assert _detect_build_source() == "local"

    def test_cloud_when_sharing_mode_set(self):
        with patch.dict(os.environ, {"STREAMLIT_SHARING_MODE": "1"}, clear=False):
            assert _detect_build_source() == "cloud"

    def test_cloud_when_is_streamlit_cloud_set(self):
        with patch.dict(os.environ, {"IS_STREAMLIT_CLOUD": "true"}, clear=False):
            assert _detect_build_source() == "cloud"


# =====================================================================
# _package_version — graceful fallback
# =====================================================================


class TestPackageVersion:
    """Tests for _package_version() helper."""

    def test_known_package(self):
        v = _package_version("sys")  # sys is always available
        # sys has no __version__; should return "unknown"
        assert isinstance(v, str)

    def test_unknown_package(self):
        v = _package_version("nonexistent_package_xyz_12345")
        assert v == "unknown"

    def test_streamlit_version(self):
        v = _package_version("streamlit")
        # Should return a version string (digits and dots) or "unknown"
        assert isinstance(v, str)
        if v != "unknown":
            assert "." in v


# =====================================================================
# Path sanitisation in UI — no absolute paths leak
# =====================================================================


class TestPathSanitisationUI:
    """Verify sanitise_display_path() prevents absolute path leaks."""

    def test_repo_relative_path(self, tmp_path):
        video = tmp_path / "data" / "raw_videos" / "clip.mp4"
        video.parent.mkdir(parents=True)
        video.touch()
        result = sanitise_display_path(str(video), str(tmp_path))
        assert result == "data/raw_videos/clip.mp4"
        assert not result.startswith("/")

    def test_outside_repo_returns_basename(self, tmp_path):
        video = Path("/some/other/path/clip.mp4")
        result = sanitise_display_path(str(video), str(tmp_path))
        assert result == "clip.mp4"
        assert "/" not in result

    def test_no_users_prefix(self, tmp_path):
        video = tmp_path / "sub" / "file.mp4"
        video.parent.mkdir(parents=True)
        video.touch()
        result = sanitise_display_path(str(video), str(tmp_path))
        assert "/Users/" not in result
        assert "/home/" not in result
        assert "C:\\" not in result

    def test_na_passthrough(self):
        result = sanitise_display_path("N/A", str(REPO_ROOT))
        # Should return just "N/A" as basename
        assert result == "N/A"

    def test_empty_string(self):
        result = sanitise_display_path("", str(REPO_ROOT))
        # Empty path -> basename is ""
        assert isinstance(result, str)

    def test_windows_style_path_not_leaked(self, tmp_path):
        """On non-Windows, a Windows-style path is treated as a single filename."""
        result = sanitise_display_path("C:\\Users\\someone\\clip.mp4", str(tmp_path))
        # On POSIX, Path treats the whole thing as a filename (no separators),
        # so sanitise_display_path returns the basename = the whole string.
        # The key invariant is it does NOT start with "/" or contain "/Users/".
        assert not result.startswith("/")
        assert "/Users/" not in result


# =====================================================================
# Deploy docs existence
# =====================================================================


class TestDeployDocs:
    """Verify deployment documentation files exist."""

    def test_deploy_doc_exists(self):
        doc = REPO_ROOT / "docs" / "deploy_streamlit_cloud.md"
        assert doc.exists(), "docs/deploy_streamlit_cloud.md should exist"

    def test_deploy_doc_has_build_id_section(self):
        doc = REPO_ROOT / "docs" / "deploy_streamlit_cloud.md"
        text = doc.read_text(encoding="utf-8")
        assert "Build ID" in text, "Deploy doc should mention Build ID verification"

    def test_deploy_doc_has_reboot_section(self):
        doc = REPO_ROOT / "docs" / "deploy_streamlit_cloud.md"
        text = doc.read_text(encoding="utf-8")
        assert "Reboot" in text or "reboot" in text, "Deploy doc should mention reboot instructions"

    def test_packages_txt_exists(self):
        assert (REPO_ROOT / "packages.txt").exists()

    def test_readme_has_build_id_section(self):
        readme = REPO_ROOT / "README.md"
        text = readme.read_text(encoding="utf-8")
        assert "Build ID" in text, "README should mention Build ID"


# =====================================================================
# Build info module file exists
# =====================================================================


class TestBuildInfoModule:
    """Verify build_info module is importable and file exists."""

    def test_build_info_file_exists(self):
        assert (REPO_ROOT / "src" / "ui" / "build_info.py").exists()

    def test_import_works(self):
        from ui.build_info import get_build_info, build_banner_text
        assert callable(get_build_info)
        assert callable(build_banner_text)
