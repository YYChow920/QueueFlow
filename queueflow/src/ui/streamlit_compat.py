"""Streamlit feature shims for cross-version compatibility.

Provides graceful fallbacks so ``scripts/33_local_ui.py`` works on
older Streamlit installs (e.g. < 1.37) without crashing:

* ``get_fragment_decorator()`` — returns ``st.fragment`` ≥ 1.37,
  ``st.experimental_fragment`` ≥ 1.33, or a no-op identity decorator.
* ``get_status_context(label)`` — returns ``st.status(label)`` ≥ 1.29,
  or a thin ``st.spinner``-based fallback.
"""

from __future__ import annotations

import contextlib
import warnings
from typing import Any, Callable


def get_fragment_decorator() -> tuple[Callable[..., Any], str]:
    """Return ``(decorator, source)`` for wrapping Streamlit fragments.

    *source* is one of ``"st.fragment"``, ``"st.experimental_fragment"``,
    or ``"noop"`` (identity decorator with a user warning).
    """
    try:
        import streamlit as st

        if hasattr(st, "fragment"):
            return st.fragment, "st.fragment"
        if hasattr(st, "experimental_fragment"):
            return st.experimental_fragment, "st.experimental_fragment"  # type: ignore[attr-defined]
    except ImportError:
        pass

    warnings.warn(
        "Streamlit fragment API not available; download buttons will cause "
        "a full page rerun. Upgrade to streamlit>=1.37 for best experience.",
        stacklevel=2,
    )

    def _noop_decorator(fn: Callable[..., Any]) -> Callable[..., Any]:  # type: ignore[return]
        return fn

    return _noop_decorator, "noop"


class _SpinnerStatusFallback:
    """Minimal drop-in for ``st.status`` that delegates to ``st.spinner``.

    Supports ``with`` context and ``.update(label=..., state=...)`` calls
    (``state`` is silently ignored since spinner has no state concept).
    """

    def __init__(self, label: str, *, expanded: bool = True) -> None:
        import streamlit as st

        self._label = label
        self._spinner = st.spinner(label)

    # Context manager protocol -----------------------------------------------
    def __enter__(self) -> "_SpinnerStatusFallback":
        self._spinner.__enter__()
        return self

    def __exit__(self, *exc: object) -> None:
        self._spinner.__exit__(*exc)

    # status-compatible API ---------------------------------------------------
    def update(self, *, label: str | None = None, state: str | None = None) -> None:  # noqa: ARG002
        if label is not None:
            self._label = label


def get_status_context() -> tuple[type | Callable[..., Any], str]:
    """Return ``(status_callable, source)`` for pipeline progress UI.

    *source* is ``"st.status"`` or ``"spinner_fallback"``.

    Usage::

        status_ctx, _ = get_status_context()
        with status_ctx("Running…", expanded=True) as s:
            s.update(label="Step 1…")
    """
    try:
        import streamlit as st

        if hasattr(st, "status"):
            return st.status, "st.status"
    except ImportError:
        pass

    return _SpinnerStatusFallback, "spinner_fallback"


# ---------------------------------------------------------------------------
# Convenience: human-readable summary of what the current env supports
# ---------------------------------------------------------------------------

def compat_warnings() -> list[str]:
    """Return a list of human-readable warnings about missing Streamlit features."""
    msgs: list[str] = []
    _, frag_src = get_fragment_decorator()
    _, status_src = get_status_context()
    if frag_src == "noop":
        msgs.append(
            "⚠️ st.fragment not available — download button clicks will cause a full page rerun. "
            "Upgrade to streamlit>=1.37."
        )
    elif frag_src == "st.experimental_fragment":
        msgs.append(
            "ℹ️ Using st.experimental_fragment (deprecated). Consider upgrading to streamlit>=1.37 "
            "for stable st.fragment support."
        )
    if status_src == "spinner_fallback":
        msgs.append(
            "⚠️ st.status not available — pipeline progress will use a simple spinner. "
            "Upgrade to streamlit>=1.29."
        )
    return msgs
