"""Tests for P16.22 — Cross-device video playback reliability helpers."""
from __future__ import annotations

from pathlib import Path

import pytest

from src.ui.workflow import (
    VIDEO_BYTES_THRESHOLD,
    read_video_bytes_safe,
    video_render_mode,
)


# ---------------------------------------------------------------------------
# video_render_mode — decision logic
# ---------------------------------------------------------------------------


class TestVideoRenderModeDecision:
    """Core bytes-vs-path decision."""

    def test_missing_file_returns_path(self, tmp_path: Path) -> None:
        result = video_render_mode(tmp_path / "nope.mp4")
        assert result["use_bytes"] is False
        assert result["reason"] == "file not found"
        assert result["size_bytes"] == 0

    def test_small_file_returns_bytes(self, tmp_path: Path) -> None:
        f = tmp_path / "small.mp4"
        f.write_bytes(b"\x00" * 1024)
        result = video_render_mode(f)
        assert result["use_bytes"] is True
        assert result["size_bytes"] == 1024

    def test_large_file_returns_path(self, tmp_path: Path) -> None:
        f = tmp_path / "large.mp4"
        # Use a custom threshold to avoid creating a huge file
        f.write_bytes(b"\x00" * 200)
        result = video_render_mode(f, bytes_threshold=100)
        assert result["use_bytes"] is False
        assert "too large" in result["reason"]
        assert result["size_bytes"] == 200

    def test_exactly_at_threshold_returns_bytes(self, tmp_path: Path) -> None:
        f = tmp_path / "exact.mp4"
        f.write_bytes(b"\x00" * 500)
        result = video_render_mode(f, bytes_threshold=500)
        assert result["use_bytes"] is True

    def test_one_over_threshold_returns_path(self, tmp_path: Path) -> None:
        f = tmp_path / "over.mp4"
        f.write_bytes(b"\x00" * 501)
        result = video_render_mode(f, bytes_threshold=500)
        assert result["use_bytes"] is False


class TestVideoRenderModeCompat:
    """Compat mode behaviour."""

    def test_compat_small_file_still_bytes(self, tmp_path: Path) -> None:
        f = tmp_path / "small.mp4"
        f.write_bytes(b"\x00" * 100)
        result = video_render_mode(f, compat_mode=True, bytes_threshold=200)
        assert result["use_bytes"] is True

    def test_compat_large_file_still_path(self, tmp_path: Path) -> None:
        """Compat mode does NOT override threshold to avoid OOM."""
        f = tmp_path / "large.mp4"
        f.write_bytes(b"\x00" * 300)
        result = video_render_mode(f, compat_mode=True, bytes_threshold=200)
        assert result["use_bytes"] is False
        assert "too large" in result["reason"]

    def test_compat_mode_false_default(self, tmp_path: Path) -> None:
        f = tmp_path / "small.mp4"
        f.write_bytes(b"\x00" * 100)
        result = video_render_mode(f)
        assert result["use_bytes"] is True  # still bytes by default


class TestVideoRenderModeReturnShape:
    """Return dict always has the expected keys."""

    def test_keys_present_when_file_exists(self, tmp_path: Path) -> None:
        f = tmp_path / "v.mp4"
        f.write_bytes(b"\x00" * 10)
        result = video_render_mode(f)
        assert set(result.keys()) == {"use_bytes", "reason", "size_bytes"}

    def test_keys_present_when_file_missing(self, tmp_path: Path) -> None:
        result = video_render_mode(tmp_path / "nope.mp4")
        assert set(result.keys()) == {"use_bytes", "reason", "size_bytes"}

    def test_size_bytes_is_int(self, tmp_path: Path) -> None:
        f = tmp_path / "v.mp4"
        f.write_bytes(b"\x00" * 42)
        result = video_render_mode(f)
        assert isinstance(result["size_bytes"], int)
        assert result["size_bytes"] == 42


# ---------------------------------------------------------------------------
# read_video_bytes_safe
# ---------------------------------------------------------------------------


class TestReadVideoBytesSafe:
    def test_reads_existing_file(self, tmp_path: Path) -> None:
        f = tmp_path / "v.mp4"
        f.write_bytes(b"hello")
        assert read_video_bytes_safe(f) == b"hello"

    def test_returns_none_for_missing(self, tmp_path: Path) -> None:
        assert read_video_bytes_safe(tmp_path / "nope.mp4") is None

    def test_returns_none_for_directory(self, tmp_path: Path) -> None:
        d = tmp_path / "dir"
        d.mkdir()
        assert read_video_bytes_safe(d) is None

    def test_accepts_string_path(self, tmp_path: Path) -> None:
        f = tmp_path / "v.mp4"
        f.write_bytes(b"abc")
        assert read_video_bytes_safe(str(f)) == b"abc"


# ---------------------------------------------------------------------------
# VIDEO_BYTES_THRESHOLD constant
# ---------------------------------------------------------------------------


class TestThresholdConstant:
    def test_default_is_80mb(self) -> None:
        assert VIDEO_BYTES_THRESHOLD == 80 * 1024 * 1024

    def test_is_int(self) -> None:
        assert isinstance(VIDEO_BYTES_THRESHOLD, int)
