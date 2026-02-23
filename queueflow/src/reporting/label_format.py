from __future__ import annotations

import textwrap


def format_clip_label(
    clip_id: str,
    pipeline: str | None,
    *,
    style: str = "clip_id_only",
    max_chars: int = 12,
) -> str:
    """Format clip labels for categorical charts.

    Styles:
    - clip_id_only: clip_id
    - clip_id_plus_pipeline: "clip_id\n(pipeline)"
    - shorten: truncate to max_chars with ellipsis
    - wrap: explicit wrapping with '\n' at max_chars

    Notes:
    - Uses explicit '\n' wrapping to avoid matplotlib auto-wrap quirks.
    - Deterministic output.
    """

    clip_id = (clip_id or "").strip()
    pipeline = (pipeline or "").strip() or None

    if max_chars <= 0:
        max_chars = 1

    if style == "clip_id_only":
        return clip_id

    if style == "clip_id_plus_pipeline":
        if pipeline:
            return f"{clip_id}\n({pipeline})"
        return clip_id

    if style == "shorten":
        return _shorten(clip_id, max_chars=max_chars)

    if style == "wrap":
        return _wrap_explicit(clip_id, max_chars=max_chars)

    raise ValueError(f"Unknown clip label style: {style}")


def _shorten(text: str, *, max_chars: int) -> str:
    text = text or ""
    if len(text) <= max_chars:
        return text

    if max_chars <= 3:
        return text[:max_chars]

    # Use ASCII ellipsis for portability (LaTeX/Markdown friendliness)
    return text[: max_chars - 3] + "..."


def _wrap_explicit(text: str, *, max_chars: int) -> str:
    text = (text or "").strip()
    if not text:
        return ""

    # Prefer word boundaries.
    lines = textwrap.wrap(
        text,
        width=max_chars,
        break_long_words=False,
        break_on_hyphens=False,
    )

    # If there were no natural breakpoints (e.g., a single long token), allow hard breaks.
    if not lines or any(len(line) > max_chars for line in lines):
        lines = textwrap.wrap(
            text,
            width=max_chars,
            break_long_words=True,
            break_on_hyphens=False,
        )

    return "\n".join(lines)
