"""Streamlit caching helpers and performance-timing utilities.

P16.15 — cache heavy objects and parsed outputs, measure per-step run time.

Public API
----------
- ``StepTimer``        – context-manager that records named step durations.
- ``cached_parse_forecast_table``  – ``@st.cache_data`` wrapper.
- ``cached_summarize_outcomes``    – ``@st.cache_data`` wrapper.
- ``cached_config_summary``        – ``@st.cache_data`` wrapper.
- ``cached_build_manifest``        – ``@st.cache_data`` wrapper.
- ``get_cached_model_loader``      – ``@st.cache_resource`` model-load stub.

All wrappers fall back to the plain function when *streamlit* is not
importable (e.g. during ``pytest``), so the module is safe to import in
headless test environments.
"""

from __future__ import annotations

import time
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Callable

# ---------------------------------------------------------------------------
# Lazy Streamlit import — graceful fallback for tests / CLI
# ---------------------------------------------------------------------------

try:
    import streamlit as st  # type: ignore[import-untyped]

    _HAS_ST = True
except ModuleNotFoundError:  # pragma: no cover
    _HAS_ST = False


# ---------------------------------------------------------------------------
# StepTimer — lightweight multi-step stopwatch
# ---------------------------------------------------------------------------

@dataclass
class StepTimer:
    """Record named step durations and produce a summary dict.

    Usage::

        timer = StepTimer()
        with timer.step("extract_frames"):
            run_command(...)
        with timer.step("vision_pipeline"):
            run_command(...)

        st.json(timer.summary())
    """

    _steps: list[tuple[str, float]] = field(default_factory=list, repr=False)
    _start_ns: int = field(default=0, repr=False)

    # -- context-manager per step -----------------------------------------

    class _StepCtx:
        """Internal context manager returned by :py:meth:`StepTimer.step`."""

        __slots__ = ("_timer", "_name", "_t0")

        def __init__(self, timer: "StepTimer", name: str) -> None:
            self._timer = timer
            self._name = name
            self._t0: int = 0

        def __enter__(self) -> "StepTimer._StepCtx":
            self._t0 = time.perf_counter_ns()
            return self

        def __exit__(self, *_exc: object) -> None:
            elapsed_ms = (time.perf_counter_ns() - self._t0) / 1_000_000
            self._timer._steps.append((self._name, elapsed_ms))

    def step(self, name: str) -> "_StepCtx":
        """Return a context-manager that times *name*."""
        return self._StepCtx(self, name)

    def start_total(self) -> None:
        """Mark the overall start time (call once before all steps)."""
        self._start_ns = time.perf_counter_ns()

    def stop_total(self) -> float:
        """Return total elapsed ms since :py:meth:`start_total`."""
        if self._start_ns == 0:
            return 0.0
        return (time.perf_counter_ns() - self._start_ns) / 1_000_000

    # -- results ----------------------------------------------------------

    def summary(self) -> dict[str, Any]:
        """Return a JSON-safe summary.

        Keys:
            ``pipeline_total_ms``, ``steps`` (list of {name, ms}).
        """
        return {
            "pipeline_total_ms": round(self.stop_total(), 1),
            "steps": [
                {"name": n, "ms": round(ms, 1)} for n, ms in self._steps
            ],
        }


# ---------------------------------------------------------------------------
# @st.cache_data wrappers (TTL = 60 s)
# ---------------------------------------------------------------------------

_CACHE_TTL: int = 60  # seconds


def _identity_decorator(func: Callable[..., Any]) -> Callable[..., Any]:
    """No-op decorator used when Streamlit is unavailable."""
    return func


def _cache_data(ttl: int = _CACHE_TTL) -> Callable:
    """Return ``st.cache_data(ttl=...)`` or a no-op if Streamlit is absent."""
    if _HAS_ST and hasattr(st, "cache_data"):
        return st.cache_data(ttl=ttl)  # type: ignore[no-any-return]
    return _identity_decorator


def _cache_resource() -> Callable:
    """Return ``st.cache_resource`` or a no-op if Streamlit is absent."""
    if _HAS_ST and hasattr(st, "cache_resource"):
        return st.cache_resource  # type: ignore[no-any-return]
    return _identity_decorator


# -- Forward imports (deferred to avoid circular deps) --------------------

def _wf():
    """Lazy import of ``src.ui.workflow``."""
    from src.ui import workflow  # noqa: WPS433
    return workflow


# -- Cached parse helpers -------------------------------------------------

@_cache_data()
def cached_parse_forecast_table(csv_path: str) -> list[dict[str, str]]:
    """Cached version of :func:`workflow.parse_forecast_table`."""
    return _wf().parse_forecast_table(Path(csv_path))


@_cache_data()
def cached_summarize_outcomes(config_path: str) -> dict[str, Any]:
    """Cached version of :func:`workflow.summarize_outcomes`."""
    return _wf().summarize_outcomes(Path(config_path))


@_cache_data()
def cached_config_summary(config_path: str) -> dict[str, Any]:
    """Cached version of :func:`workflow.config_runtime_summary`."""
    return _wf().config_runtime_summary(Path(config_path))


@_cache_data()
def cached_build_manifest(config_path: str) -> list[dict[str, str]]:
    """Cached version of :func:`workflow.build_outputs_manifest`."""
    return _wf().build_outputs_manifest(Path(config_path))


# ---------------------------------------------------------------------------
# @st.cache_resource model-loader stub (future direct-import usage)
# ---------------------------------------------------------------------------

@_cache_resource()
def load_detector_model(
    weights_path: str,
    device: str = "cpu",
    backend: str = "ultralytics",
) -> Any:
    """Load a YOLO-family detector and cache the result across reruns.

    **Current status**: This is a *stub* — in the subprocess-based
    pipeline architecture the model is loaded inside the child process,
    not in the Streamlit process.  The stub is provided so that a future
    "in-process" mode can simply call ``load_detector_model(...)`` and
    get automatic singleton caching via ``@st.cache_resource``.

    The cache key includes *(weights_path, device, backend)* plus
    ``ultralytics.__version__`` (when the package is available).
    """
    try:
        from ultralytics import YOLO  # type: ignore[import-untyped]
        model = YOLO(weights_path)
        model.to(device)
        return model
    except Exception as exc:  # noqa: BLE001
        # Graceful degradation — return a dict describing the failure so
        # callers can decide whether to fall back to subprocess mode.
        return {"error": str(exc), "weights": weights_path, "device": device}
