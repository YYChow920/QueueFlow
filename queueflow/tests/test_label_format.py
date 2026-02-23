from __future__ import annotations

import pytest

from reporting.label_format import format_clip_label


def test_clip_id_only_returns_clip_id() -> None:
    assert format_clip_label("my_clip_01", None, style="clip_id_only", max_chars=12) == "my_clip_01"


def test_clip_id_plus_pipeline_includes_newline() -> None:
    label = format_clip_label("clipA", "solutions", style="clip_id_plus_pipeline", max_chars=12)
    assert "\n" in label
    assert label.split("\n", 1)[0] == "clipA"
    assert "solutions" in label


def test_shorten_truncates_with_ellipsis_deterministically() -> None:
    label = format_clip_label("ABCDEFGHIJKLMNO", None, style="shorten", max_chars=8)
    assert label == "ABCDE..."


def test_wrap_inserts_newlines_and_respects_max_chars() -> None:
    # Prefer word boundaries; should wrap into multiple lines.
    label = format_clip_label("alpha beta gamma delta", None, style="wrap", max_chars=10)
    assert "\n" in label
    for line in label.splitlines():
        assert len(line) <= 10


def test_wrap_hard_breaks_long_token_when_needed() -> None:
    label = format_clip_label("supercalifragilistic", None, style="wrap", max_chars=6)
    assert "\n" in label
    for line in label.splitlines():
        assert len(line) <= 6


def test_unknown_style_raises() -> None:
    with pytest.raises(ValueError):
        format_clip_label("x", None, style="nope", max_chars=12)
