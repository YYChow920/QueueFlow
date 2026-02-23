"""P16.23 — Build information for QueueFlow UI.

Provides a ``get_build_info()`` helper that returns a JSON-safe dict
with version stamps and a short git SHA so users can confirm which
build is deployed.

Every value is a plain Python string — safe for ``json.dumps``,
``st.json``, and display in the UI.
"""

from __future__ import annotations

import os
import subprocess
import sys
from datetime import datetime, timezone
from pathlib import Path

# Computed once at import time so every call returns the same snapshot.
_BUILD_TIME_UTC: str = datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")


def _git_sha_short(repo_root: str | Path | None = None) -> str:
    """Best-effort short git SHA; returns ``'unknown'`` on failure."""
    try:
        cwd = str(repo_root) if repo_root else None
        result = subprocess.run(
            ["git", "rev-parse", "--short", "HEAD"],
            capture_output=True,
            text=True,
            cwd=cwd,
            timeout=5,
        )
        if result.returncode == 0:
            return result.stdout.strip()
    except Exception:
        pass
    return "unknown"


def _package_version(module_name: str) -> str:
    """Return ``__version__`` of an installed package, or ``'unknown'``."""
    try:
        mod = __import__(module_name)
        return getattr(mod, "__version__", "unknown")
    except Exception:
        return "unknown"


def _detect_build_source() -> str:
    """Return ``'cloud'`` or ``'local'`` based on runtime environment."""
    cloud_vars = (
        "STREAMLIT_SHARING_MODE",
        "IS_STREAMLIT_CLOUD",
        "STREAMLIT_SERVER_ADDRESS",
    )
    if any(os.environ.get(v) for v in cloud_vars):
        return "cloud"
    return "local"


def get_build_info(repo_root: str | Path | None = None) -> dict[str, str]:
    """Return a JSON-safe dict of build / version metadata.

    Keys
    ----
    build_time_utc : str
        ISO-8601 timestamp captured when the module was first imported
        (i.e. when the Streamlit app process started).
    git_sha_short : str
        First 7 chars of ``HEAD`` commit, or ``'unknown'``.
    python_version : str
        e.g. ``'3.12.1'``.
    streamlit_version : str
    ultralytics_version : str
    opencv_version : str
    build_source : str
        ``'cloud'`` or ``'local'``.
    repo_name : str
        Name of the repository directory.
    """
    rr = Path(repo_root) if repo_root else None
    return {
        "build_time_utc": _BUILD_TIME_UTC,
        "git_sha_short": _git_sha_short(rr),
        "python_version": f"{sys.version_info.major}.{sys.version_info.minor}.{sys.version_info.micro}",
        "streamlit_version": _package_version("streamlit"),
        "ultralytics_version": _package_version("ultralytics"),
        "opencv_version": _package_version("cv2"),
        "build_source": _detect_build_source(),
        "repo_name": rr.name if rr else "QueueFlow",
    }


def build_banner_text(info: dict[str, str] | None = None, repo_root: str | Path | None = None) -> str:
    """Return a one-line banner string for the UI header.

    Example::

        Build abc1234 · 2026-02-23T12:00:00Z · Streamlit 1.38.0 · Ultralytics 8.2.0
    """
    if info is None:
        info = get_build_info(repo_root)
    parts = [
        f"Build {info.get('git_sha_short', '?')}",
        info.get("build_time_utc", "?"),
        f"Streamlit {info.get('streamlit_version', '?')}",
        f"Ultralytics {info.get('ultralytics_version', '?')}",
    ]
    return " · ".join(parts)
