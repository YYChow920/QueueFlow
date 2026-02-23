"""Tests for P16.17 — Launcher diagnostics + Doctor helpers."""
from __future__ import annotations

import json
import sys
from pathlib import Path
from unittest.mock import patch

import pytest

from src.ui.workflow import doctor_diagnostics


# ---------------------------------------------------------------------------
# Doctor diagnostics
# ---------------------------------------------------------------------------


class TestDoctorDiagnostics:
    """Verify doctor_diagnostics returns JSON-safe, well-structured data."""

    def test_returns_dict(self, tmp_path: Path) -> None:
        result = doctor_diagnostics(tmp_path)
        assert isinstance(result, dict)

    def test_json_serialisable(self, tmp_path: Path) -> None:
        result = doctor_diagnostics(tmp_path)
        # Must not raise
        text = json.dumps(result, ensure_ascii=False)
        parsed = json.loads(text)
        assert isinstance(parsed, dict)

    def test_contains_required_keys(self, tmp_path: Path) -> None:
        result = doctor_diagnostics(tmp_path)
        expected_keys = {
            "python_version",
            "python_executable",
            "streamlit_version",
            "ultralytics_version",
            "opencv_version",
            "ffmpeg_available",
            "repo_root",
            "runtime_uploads_dir",
            "runtime_uploads_exists",
            "outputs_dir",
            "outputs_dir_exists",
            "config_toml_exists",
            "max_upload_size_mb",
            "upload_limit_guidance",
            "common_fixes",
        }
        assert expected_keys.issubset(set(result.keys()))

    def test_common_fixes_is_list_of_strings(self, tmp_path: Path) -> None:
        result = doctor_diagnostics(tmp_path)
        fixes = result["common_fixes"]
        assert isinstance(fixes, list)
        assert all(isinstance(f, str) for f in fixes)
        assert len(fixes) >= 3  # at least a few useful entries

    def test_python_version_matches_runtime(self, tmp_path: Path) -> None:
        result = doctor_diagnostics(tmp_path)
        assert sys.version.split()[0] in str(result["python_version"])

    def test_config_toml_not_exists_by_default(self, tmp_path: Path) -> None:
        result = doctor_diagnostics(tmp_path)
        assert result["config_toml_exists"] is False
        assert result["max_upload_size_mb"] == 200  # default

    def test_config_toml_reads_max_upload(self, tmp_path: Path) -> None:
        st_dir = tmp_path / ".streamlit"
        st_dir.mkdir()
        (st_dir / "config.toml").write_text(
            "[server]\nmaxUploadSize = 500\n", encoding="utf-8"
        )
        result = doctor_diagnostics(tmp_path)
        assert result["config_toml_exists"] is True
        assert result["max_upload_size_mb"] == 500

    def test_uploads_dir_exists_flag(self, tmp_path: Path) -> None:
        result = doctor_diagnostics(tmp_path)
        assert result["runtime_uploads_exists"] is False
        # Create the dir and re-check
        (tmp_path / "data" / "raw_videos" / "runtime_uploads").mkdir(parents=True)
        result2 = doctor_diagnostics(tmp_path)
        assert result2["runtime_uploads_exists"] is True

    def test_outputs_dir_exists_flag(self, tmp_path: Path) -> None:
        result = doctor_diagnostics(tmp_path)
        assert result["outputs_dir_exists"] is False
        (tmp_path / "data" / "processed").mkdir(parents=True)
        result2 = doctor_diagnostics(tmp_path)
        assert result2["outputs_dir_exists"] is True

    def test_ffmpeg_available_is_bool(self, tmp_path: Path) -> None:
        result = doctor_diagnostics(tmp_path)
        assert isinstance(result["ffmpeg_available"], bool)

    def test_upload_limit_guidance_is_string(self, tmp_path: Path) -> None:
        result = doctor_diagnostics(tmp_path)
        assert isinstance(result["upload_limit_guidance"], str)
        assert "config.toml" in result["upload_limit_guidance"]


# ---------------------------------------------------------------------------
# Launcher validation (imported from scripts/34_launch_ui.py)
# ---------------------------------------------------------------------------

# We import the validation functions by adding the scripts dir to path
_SCRIPTS_DIR = Path(__file__).resolve().parents[1] / "scripts"


@pytest.fixture()
def _launcher_module():
    """Import 34_launch_ui as a module."""
    import importlib.util
    spec = importlib.util.spec_from_file_location(
        "launch_ui", _SCRIPTS_DIR / "34_launch_ui.py"
    )
    assert spec is not None and spec.loader is not None
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


class TestLauncherValidation:
    """Test the launcher pre-flight check functions."""

    def test_check_python_version_ok(self, _launcher_module) -> None:
        ok, msg = _launcher_module.check_python_version()
        # We're running on 3.10+
        assert ok is True
        assert "✅" in msg

    def test_check_streamlit_ok(self, _launcher_module) -> None:
        ok, msg = _launcher_module.check_streamlit()
        # streamlit should be installed in our test venv
        assert ok is True
        assert "✅" in msg

    def test_check_ultralytics(self, _launcher_module) -> None:
        # Just verify it returns a tuple
        ok, msg = _launcher_module.check_ultralytics()
        assert isinstance(ok, bool)
        assert isinstance(msg, str)

    def test_check_app_script(self, _launcher_module) -> None:
        ok, msg = _launcher_module.check_app_script()
        assert ok is True

    def test_run_all_checks_returns_list(self, _launcher_module) -> None:
        results = _launcher_module.run_all_checks()
        assert isinstance(results, list)
        assert len(results) == 4
        for r in results:
            assert "name" in r
            assert "ok" in r
            assert "message" in r

    def test_run_all_checks_json_safe(self, _launcher_module) -> None:
        results = _launcher_module.run_all_checks()
        text = json.dumps(results)
        assert isinstance(json.loads(text), list)

    def test_build_launch_command(self, _launcher_module) -> None:
        cmd = _launcher_module.build_launch_command()
        assert isinstance(cmd, list)
        assert "streamlit" in " ".join(cmd)
        assert "--server.headless" in cmd
        assert "33_local_ui.py" in " ".join(cmd)

    def test_version_tuple_parse(self, _launcher_module) -> None:
        assert _launcher_module._version_tuple("1.37.0") == (1, 37, 0)
        assert _launcher_module._version_tuple("2.0") == (2, 0)
        # "0rc1" is not purely numeric → stripped; result is (1, 37)
        assert _launcher_module._version_tuple("1.37.0rc1") == (1, 37)

    def test_check_streamlit_missing(self, _launcher_module) -> None:
        """When streamlit is not importable, check returns failure."""
        import builtins
        original_import = builtins.__import__

        def mock_import(name, *args, **kwargs):
            if name == "streamlit":
                raise ImportError("mocked")
            return original_import(name, *args, **kwargs)

        with patch("builtins.__import__", side_effect=mock_import):
            ok, msg = _launcher_module.check_streamlit()
            assert ok is False
            assert "not installed" in msg
