"""Tests for P16.21 — Cloud-mode detection + deployment hardening helpers."""
from __future__ import annotations

from pathlib import Path

import pytest

from src.ui.workflow import (
    cloud_upload_warning,
    cloud_video_format_warning,
    is_cloud_runtime,
)


# ---------------------------------------------------------------------------
# is_cloud_runtime — config flag
# ---------------------------------------------------------------------------


class TestIsCloudRuntimeConfigFlag:
    """Config-flag path takes priority over env vars."""

    def test_cloud_flag(self) -> None:
        assert is_cloud_runtime(config_flag="cloud", env={}) is True

    def test_Cloud_flag_case_insensitive(self) -> None:
        assert is_cloud_runtime(config_flag="Cloud", env={}) is True

    def test_CLOUD_flag_upper(self) -> None:
        assert is_cloud_runtime(config_flag="CLOUD", env={}) is True

    def test_local_flag(self) -> None:
        assert is_cloud_runtime(config_flag="local", env={}) is False

    def test_Local_flag_case_insensitive(self) -> None:
        assert is_cloud_runtime(config_flag="Local", env={}) is False

    def test_cloud_flag_with_whitespace(self) -> None:
        assert is_cloud_runtime(config_flag="  cloud  ", env={}) is True

    def test_local_flag_with_whitespace(self) -> None:
        assert is_cloud_runtime(config_flag="  local  ", env={}) is False

    def test_unknown_flag_falls_through_to_env(self) -> None:
        """Unknown flag value → fall through to env-var check."""
        assert is_cloud_runtime(config_flag="auto", env={}) is False
        assert is_cloud_runtime(
            config_flag="auto",
            env={"STREAMLIT_SHARING_MODE": "1"},
        ) is True

    def test_empty_flag_falls_through(self) -> None:
        assert is_cloud_runtime(config_flag="", env={}) is False


# ---------------------------------------------------------------------------
# is_cloud_runtime — env var detection
# ---------------------------------------------------------------------------


class TestIsCloudRuntimeEnvVars:
    """Env-var detection when no config flag is provided."""

    def test_no_env_vars_returns_false(self) -> None:
        assert is_cloud_runtime(env={}) is False

    def test_streamlit_sharing_mode(self) -> None:
        assert is_cloud_runtime(env={"STREAMLIT_SHARING_MODE": "1"}) is True

    def test_is_streamlit_cloud(self) -> None:
        assert is_cloud_runtime(env={"IS_STREAMLIT_CLOUD": "true"}) is True

    def test_streamlit_server_address(self) -> None:
        assert is_cloud_runtime(env={"STREAMLIT_SERVER_ADDRESS": "0.0.0.0"}) is True

    def test_unrelated_env_vars_ignored(self) -> None:
        assert is_cloud_runtime(env={"HOME": "/home/user", "PATH": "/usr/bin"}) is False

    def test_empty_value_is_falsy(self) -> None:
        assert is_cloud_runtime(env={"STREAMLIT_SHARING_MODE": ""}) is False

    def test_config_flag_none_uses_env(self) -> None:
        assert is_cloud_runtime(
            config_flag=None,
            env={"STREAMLIT_SHARING_MODE": "1"},
        ) is True

    def test_config_flag_cloud_overrides_empty_env(self) -> None:
        """Config flag 'cloud' wins even if no env vars are set."""
        assert is_cloud_runtime(config_flag="cloud", env={}) is True

    def test_config_flag_local_overrides_env_vars(self) -> None:
        """Config flag 'local' wins even if env vars suggest cloud."""
        assert is_cloud_runtime(
            config_flag="local",
            env={"STREAMLIT_SHARING_MODE": "1"},
        ) is False


# ---------------------------------------------------------------------------
# cloud_upload_warning
# ---------------------------------------------------------------------------


class TestCloudUploadWarning:
    def test_contains_cloud_mode(self) -> None:
        msg = cloud_upload_warning()
        assert "Cloud mode" in msg

    def test_contains_default_limit(self) -> None:
        msg = cloud_upload_warning()
        assert "200 MB" in msg

    def test_custom_limit(self) -> None:
        msg = cloud_upload_warning(max_mb=500)
        assert "500 MB" in msg

    def test_mentions_disabled_local_path(self) -> None:
        msg = cloud_upload_warning()
        assert "disabled" in msg.lower()


# ---------------------------------------------------------------------------
# cloud_video_format_warning
# ---------------------------------------------------------------------------


class TestCloudVideoFormatWarning:
    def test_mentions_webm(self) -> None:
        msg = cloud_video_format_warning()
        assert ".webm" in msg

    def test_mentions_mp4(self) -> None:
        msg = cloud_video_format_warning()
        assert ".mp4" in msg

    def test_mentions_avi(self) -> None:
        msg = cloud_video_format_warning()
        assert ".avi" in msg


# ---------------------------------------------------------------------------
# packages.txt existence (deployment artifact)
# ---------------------------------------------------------------------------


class TestPackagesTxt:
    def test_packages_txt_exists(self) -> None:
        repo = Path(__file__).resolve().parents[1]
        pkg = repo / "packages.txt"
        assert pkg.exists(), "packages.txt must exist for Community Cloud deployment"

    def test_packages_txt_contains_ffmpeg(self) -> None:
        repo = Path(__file__).resolve().parents[1]
        pkg = repo / "packages.txt"
        content = pkg.read_text(encoding="utf-8")
        assert "ffmpeg" in content


# ---------------------------------------------------------------------------
# .streamlit/config.toml existence (single config)
# ---------------------------------------------------------------------------


class TestStreamlitConfig:
    def test_config_toml_exists(self) -> None:
        repo = Path(__file__).resolve().parents[1]
        cfg = repo / ".streamlit" / "config.toml"
        assert cfg.exists(), ".streamlit/config.toml must exist"

    def test_config_toml_has_max_upload_size(self) -> None:
        repo = Path(__file__).resolve().parents[1]
        cfg = repo / ".streamlit" / "config.toml"
        content = cfg.read_text(encoding="utf-8")
        assert "maxUploadSize" in content

    def test_config_toml_has_headless(self) -> None:
        repo = Path(__file__).resolve().parents[1]
        cfg = repo / ".streamlit" / "config.toml"
        content = cfg.read_text(encoding="utf-8")
        assert "headless" in content


# ---------------------------------------------------------------------------
# deploy_streamlit_cloud.md existence
# ---------------------------------------------------------------------------


class TestDeployDoc:
    def test_deploy_doc_exists(self) -> None:
        repo = Path(__file__).resolve().parents[1]
        doc = repo / "docs" / "deploy_streamlit_cloud.md"
        assert doc.exists()

    def test_deploy_doc_mentions_entrypoint(self) -> None:
        repo = Path(__file__).resolve().parents[1]
        doc = repo / "docs" / "deploy_streamlit_cloud.md"
        content = doc.read_text(encoding="utf-8")
        assert "33_local_ui.py" in content

    def test_deploy_doc_mentions_ephemeral(self) -> None:
        repo = Path(__file__).resolve().parents[1]
        doc = repo / "docs" / "deploy_streamlit_cloud.md"
        content = doc.read_text(encoding="utf-8")
        assert "ephemeral" in content.lower()
