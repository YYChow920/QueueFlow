#!/usr/bin/env python3
"""QueueFlow Local UI Launcher with pre-flight diagnostics.

P16.17 — validates environment, prints the exact command, and launches Streamlit.

Usage::

    python scripts/34_launch_ui.py          # validate + launch
    python scripts/34_launch_ui.py --check  # validate only (dry-run)
"""
from __future__ import annotations

import subprocess
import sys
from pathlib import Path


# ---------------------------------------------------------------------------
# Constants
# ---------------------------------------------------------------------------

_MIN_PYTHON = (3, 10)
_MIN_STREAMLIT = "1.37.0"

REPO_ROOT = Path(__file__).resolve().parents[1]
APP_SCRIPT = REPO_ROOT / "scripts" / "33_local_ui.py"


# ---------------------------------------------------------------------------
# Validation helpers
# ---------------------------------------------------------------------------


def _version_tuple(version_str: str) -> tuple[int, ...]:
    """Parse '1.37.0' -> (1, 37, 0)."""
    parts: list[int] = []
    for p in version_str.strip().split("."):
        try:
            parts.append(int(p))
        except ValueError:
            break
    return tuple(parts)


def check_python_version() -> tuple[bool, str]:
    """Return (ok, message) for Python version check."""
    v = sys.version_info[:2]
    if v >= _MIN_PYTHON:
        return True, f"Python {v[0]}.{v[1]} ✅"
    return False, (
        f"Python {v[0]}.{v[1]} is below minimum {_MIN_PYTHON[0]}.{_MIN_PYTHON[1]}. "
        "Please upgrade to Python 3.10+."
    )


def check_streamlit() -> tuple[bool, str]:
    """Return (ok, message) for Streamlit availability and version."""
    try:
        import streamlit as st  # type: ignore[import-untyped]
        ver = getattr(st, "__version__", "0.0.0")
        if _version_tuple(ver) >= _version_tuple(_MIN_STREAMLIT):
            return True, f"streamlit {ver} ✅"
        return False, (
            f"streamlit {ver} is below recommended {_MIN_STREAMLIT}. "
            f"Upgrade: pip install 'streamlit>={_MIN_STREAMLIT}'"
        )
    except ImportError:
        return False, (
            "streamlit is not installed. "
            "Install: pip install -r requirements.txt"
        )


def check_ultralytics() -> tuple[bool, str]:
    """Return (ok, message) for ultralytics import."""
    try:
        import ultralytics  # type: ignore[import-untyped]
        ver = getattr(ultralytics, "__version__", "unknown")
        return True, f"ultralytics {ver} ✅"
    except ImportError:
        return False, (
            "ultralytics is not installed. "
            "Install: pip install -r requirements.txt"
        )


def check_app_script() -> tuple[bool, str]:
    """Return (ok, message) for the main UI script presence."""
    if APP_SCRIPT.exists():
        return True, f"UI script found: {APP_SCRIPT.name} ✅"
    return False, f"UI script not found: {APP_SCRIPT}"


def run_all_checks() -> list[dict[str, object]]:
    """Run all pre-flight checks. Returns a list of result dicts."""
    checks = [
        ("Python version", check_python_version),
        ("Streamlit", check_streamlit),
        ("Ultralytics", check_ultralytics),
        ("UI script", check_app_script),
    ]
    results: list[dict[str, object]] = []
    for name, fn in checks:
        ok, msg = fn()
        results.append({"name": name, "ok": ok, "message": msg})
    return results


# ---------------------------------------------------------------------------
# Launch
# ---------------------------------------------------------------------------


def build_launch_command() -> list[str]:
    """Return the exact command list to launch Streamlit."""
    return [
        sys.executable,
        "-m",
        "streamlit",
        "run",
        str(APP_SCRIPT),
        "--server.headless",
        "true",
        "--browser.gatherUsageStats",
        "false",
    ]


def main() -> int:
    """Validate environment, print command, and launch."""
    print("[QueueFlow] Pre-flight checks...")
    results = run_all_checks()
    all_ok = True
    for r in results:
        status = "✅" if r["ok"] else "❌"
        print(f"  {status} {r['name']}: {r['message']}")
        if not r["ok"]:
            all_ok = False

    if "--check" in sys.argv:
        print()
        if all_ok:
            print("[QueueFlow] All checks passed (dry-run mode).")
            return 0
        print("[QueueFlow] Some checks failed. Fix the issues above.")
        return 1

    if not all_ok:
        # Only block on critical failures (Python version, missing script)
        critical_fail = any(
            not r["ok"]
            for r in results
            if r["name"] in ("Python version", "UI script")
        )
        if critical_fail:
            print("\n[QueueFlow] Critical check(s) failed. Cannot launch.")
            return 1
        print("\n[QueueFlow] Non-critical warnings above. Launching anyway...")

    cmd = build_launch_command()
    print(f"\n[QueueFlow] Command:\n  {' '.join(cmd)}\n")
    print("[QueueFlow] Launching local UI...")
    print("[QueueFlow] Open your browser at the URL shown by Streamlit (typically http://localhost:8501).")
    print("[QueueFlow] Press Ctrl+C to stop.\n")

    return subprocess.call(cmd, cwd=str(REPO_ROOT))


if __name__ == "__main__":
    raise SystemExit(main())
