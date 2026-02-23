"""Tests for P16.19 — Uploaded video preview helpers."""
from __future__ import annotations

import json
from pathlib import Path

import pytest

from src.ui.workflow import (
    detect_video_mime,
    sanitise_display_path,
    uploaded_video_preview_meta,
)


# ---------------------------------------------------------------------------
# detect_video_mime
# ---------------------------------------------------------------------------


class TestDetectVideoMime:

    def test_mp4(self) -> None:
        assert detect_video_mime("clip.mp4") == "video/mp4"

    def test_m4v(self) -> None:
        assert detect_video_mime("clip.m4v") == "video/mp4"

    def test_mov(self) -> None:
        assert detect_video_mime("clip.mov") == "video/quicktime"

    def test_webm(self) -> None:
        assert detect_video_mime("clip.webm") == "video/webm"

    def test_avi(self) -> None:
        assert detect_video_mime("clip.avi") == "video/x-msvideo"

    def test_mkv(self) -> None:
        assert detect_video_mime("clip.mkv") == "video/x-matroska"

    def test_unknown_falls_back(self) -> None:
        assert detect_video_mime("clip.flv") == "video/mp4"

    def test_uppercase_extension(self) -> None:
        assert detect_video_mime("clip.MP4") == "video/mp4"

    def test_path_object(self) -> None:
        assert detect_video_mime(Path("/tmp/clip.webm")) == "video/webm"


# ---------------------------------------------------------------------------
# sanitise_display_path
# ---------------------------------------------------------------------------


class TestSanitiseDisplayPath:

    def test_relative_under_repo(self, tmp_path: Path) -> None:
        video = tmp_path / "data" / "raw_videos" / "clip.mp4"
        video.parent.mkdir(parents=True)
        video.touch()
        result = sanitise_display_path(str(video), str(tmp_path))
        assert result == "data/raw_videos/clip.mp4"

    def test_outside_repo_returns_basename(self, tmp_path: Path) -> None:
        video = Path("/some/other/place/clip.mp4")
        result = sanitise_display_path(str(video), str(tmp_path))
        assert result == "clip.mp4"

    def test_path_objects(self, tmp_path: Path) -> None:
        video = tmp_path / "uploads" / "v.mov"
        result = sanitise_display_path(video, tmp_path)
        assert result == "uploads/v.mov"

    def test_same_as_repo_root(self, tmp_path: Path) -> None:
        result = sanitise_display_path(str(tmp_path), str(tmp_path))
        assert result == "."


# ---------------------------------------------------------------------------
# uploaded_video_preview_meta
# ---------------------------------------------------------------------------


class TestUploadedVideoPreviewMeta:

    def test_existing_file(self, tmp_path: Path) -> None:
        video = tmp_path / "data" / "clip.mp4"
        video.parent.mkdir(parents=True)
        video.write_bytes(b"\x00" * 5_000_000)  # 5 MB
        meta = {"size_bytes": 5_000_000, "ext": ".mp4"}
        result = uploaded_video_preview_meta(str(video), meta, str(tmp_path))

        assert result["exists"] == "yes"
        assert result["mime"] == "video/mp4"
        assert result["filename"] == "clip.mp4"
        assert "5.0 MB" in result["size_human"]
        assert result["display_path"] == "data/clip.mp4"
        assert result["extension"] == ".mp4"

    def test_missing_file(self, tmp_path: Path) -> None:
        result = uploaded_video_preview_meta(
            str(tmp_path / "missing.webm"), None, str(tmp_path)
        )
        assert result["exists"] == "no"
        assert result["mime"] == "video/webm"
        assert result["size_human"] == "0 B"
        assert result["filename"] == "missing.webm"

    def test_json_serialisable(self, tmp_path: Path) -> None:
        video = tmp_path / "v.mov"
        video.write_bytes(b"\x00" * 1500)
        result = uploaded_video_preview_meta(str(video), None, str(tmp_path))
        text = json.dumps(result)
        assert isinstance(json.loads(text), dict)

    def test_meta_overrides_size(self, tmp_path: Path) -> None:
        video = tmp_path / "v.mp4"
        video.write_bytes(b"\x00" * 100)  # actual 100 bytes
        meta = {"size_bytes": 2_000_000, "ext": ".mp4"}
        result = uploaded_video_preview_meta(str(video), meta, str(tmp_path))
        assert "2.0 MB" in result["size_human"]

    def test_small_file_kb(self, tmp_path: Path) -> None:
        video = tmp_path / "v.mp4"
        video.write_bytes(b"\x00" * 50_000)
        result = uploaded_video_preview_meta(str(video), None, str(tmp_path))
        assert "KB" in result["size_human"]

    def test_tiny_file_bytes(self, tmp_path: Path) -> None:
        video = tmp_path / "v.mp4"
        video.write_bytes(b"\x00" * 500)
        result = uploaded_video_preview_meta(str(video), None, str(tmp_path))
        assert "500 B" == result["size_human"]

    def test_required_keys_present(self, tmp_path: Path) -> None:
        video = tmp_path / "v.mp4"
        video.write_bytes(b"\x00")
        result = uploaded_video_preview_meta(str(video), None, str(tmp_path))
        expected = {"display_path", "exists", "mime", "size_human", "extension", "filename"}
        assert expected == set(result.keys())
