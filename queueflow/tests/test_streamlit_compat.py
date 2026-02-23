"""Tests for ``src/ui/streamlit_compat`` shims.

All tests mock the ``streamlit`` module so they run without a live
Streamlit server and can simulate old/new Streamlit versions.
"""

from __future__ import annotations

import sys
import types
from unittest import mock


# ---------------------------------------------------------------------------
# Helpers — build a fake ``streamlit`` module with controlled attributes
# ---------------------------------------------------------------------------

def _make_fake_st(*, has_fragment: bool, has_experimental_fragment: bool, has_status: bool) -> types.ModuleType:
    """Return a module-like object pretending to be ``streamlit``."""
    fake = types.ModuleType("streamlit")
    if has_fragment:
        fake.fragment = lambda fn: fn  # type: ignore[attr-defined]
    if has_experimental_fragment:
        fake.experimental_fragment = lambda fn: fn  # type: ignore[attr-defined]
    if has_status:
        class _FakeStatus:
            def __init__(self, *a, **kw):
                pass
            def __enter__(self):
                return self
            def __exit__(self, *exc):
                pass
            def update(self, **kw):
                pass
        fake.status = _FakeStatus  # type: ignore[attr-defined]
    # Always provide spinner as baseline
    from contextlib import contextmanager

    @contextmanager
    def _spinner(label: str):
        yield

    fake.spinner = _spinner  # type: ignore[attr-defined]
    return fake


# ---------------------------------------------------------------------------
# Fragment shim tests
# ---------------------------------------------------------------------------

def test_fragment_shim_prefers_st_fragment() -> None:
    fake = _make_fake_st(has_fragment=True, has_experimental_fragment=True, has_status=True)
    with mock.patch.dict(sys.modules, {"streamlit": fake}):
        # Force reimport
        import importlib
        import src.ui.streamlit_compat as mod
        importlib.reload(mod)
        deco, source = mod.get_fragment_decorator()
    assert source == "st.fragment"
    # decorator should be the fake's fragment
    assert deco is fake.fragment  # type: ignore[attr-defined]


def test_fragment_shim_falls_back_to_experimental() -> None:
    fake = _make_fake_st(has_fragment=False, has_experimental_fragment=True, has_status=True)
    with mock.patch.dict(sys.modules, {"streamlit": fake}):
        import importlib
        import src.ui.streamlit_compat as mod
        importlib.reload(mod)
        deco, source = mod.get_fragment_decorator()
    assert source == "st.experimental_fragment"
    assert deco is fake.experimental_fragment  # type: ignore[attr-defined]


def test_fragment_shim_noop_when_both_missing() -> None:
    fake = _make_fake_st(has_fragment=False, has_experimental_fragment=False, has_status=True)
    with mock.patch.dict(sys.modules, {"streamlit": fake}):
        import importlib
        import src.ui.streamlit_compat as mod
        importlib.reload(mod)
        import warnings
        with warnings.catch_warnings(record=True) as w:
            warnings.simplefilter("always")
            deco, source = mod.get_fragment_decorator()
    assert source == "noop"
    # Should have emitted a warning
    assert any("fragment" in str(x.message).lower() for x in w)
    # No-op decorator just returns the function unchanged
    def _sample():
        pass
    assert deco(_sample) is _sample


# ---------------------------------------------------------------------------
# Status shim tests
# ---------------------------------------------------------------------------

def test_status_shim_returns_st_status_when_present() -> None:
    fake = _make_fake_st(has_fragment=True, has_experimental_fragment=False, has_status=True)
    with mock.patch.dict(sys.modules, {"streamlit": fake}):
        import importlib
        import src.ui.streamlit_compat as mod
        importlib.reload(mod)
        ctx, source = mod.get_status_context()
    assert source == "st.status"
    assert ctx is fake.status  # type: ignore[attr-defined]


def test_status_shim_uses_spinner_fallback_when_missing() -> None:
    fake = _make_fake_st(has_fragment=True, has_experimental_fragment=False, has_status=False)
    with mock.patch.dict(sys.modules, {"streamlit": fake}):
        import importlib
        import src.ui.streamlit_compat as mod
        importlib.reload(mod)
        ctx, source = mod.get_status_context()
    assert source == "spinner_fallback"
    # Fallback is our _SpinnerStatusFallback class
    assert ctx is mod._SpinnerStatusFallback


def test_spinner_fallback_context_and_update() -> None:
    """_SpinnerStatusFallback can be used as a context manager with .update()."""
    fake = _make_fake_st(has_fragment=True, has_experimental_fragment=False, has_status=False)
    with mock.patch.dict(sys.modules, {"streamlit": fake}):
        import importlib
        import src.ui.streamlit_compat as mod
        importlib.reload(mod)
        fb = mod._SpinnerStatusFallback("test label")
        with fb as s:
            s.update(label="step 2", state="complete")
            assert s._label == "step 2"


# ---------------------------------------------------------------------------
# compat_warnings tests
# ---------------------------------------------------------------------------

def test_compat_warnings_empty_when_all_present() -> None:
    fake = _make_fake_st(has_fragment=True, has_experimental_fragment=False, has_status=True)
    with mock.patch.dict(sys.modules, {"streamlit": fake}):
        import importlib
        import src.ui.streamlit_compat as mod
        importlib.reload(mod)
        msgs = mod.compat_warnings()
    assert msgs == []


def test_compat_warnings_reports_missing_features() -> None:
    fake = _make_fake_st(has_fragment=False, has_experimental_fragment=False, has_status=False)
    with mock.patch.dict(sys.modules, {"streamlit": fake}):
        import importlib
        import src.ui.streamlit_compat as mod
        importlib.reload(mod)
        import warnings
        with warnings.catch_warnings(record=True):
            warnings.simplefilter("always")
            msgs = mod.compat_warnings()
    assert len(msgs) == 2
    assert any("fragment" in m.lower() for m in msgs)
    assert any("status" in m.lower() for m in msgs)
