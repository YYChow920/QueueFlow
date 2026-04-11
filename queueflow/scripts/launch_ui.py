#!/usr/bin/env python3
"""QueueFlow Local UI Launcher.
    python scripts/launch_ui.py   # validate + launch #(dry-run)

Report linkage:
- Chapter 4.1 (local proof-of-concept launch path)
- Chapter 4.1.4 (Streamlit launcher support and pre-flight checks)

Reference linkage used in report:
- [1] Python standard library docs (argparse/subprocess/path handling)
- [2] Streamlit docs (local app launch behavior)
- [3] VS Code Python workflow context
"""
from __future__ import annotations
import argparse
import socket
import subprocess
import sys
import time
import urllib.error
import urllib.request
import webbrowser
from pathlib import Path

# Launcher constraints used by the final demo path.
# These values are intentionally strict so demo URL and checks stay stable.
_MIN_PYTHON = (3, 10)
_MIN_STREAMLIT = "1.37.0"
_PREFERRED_PORT = 8501
_LOCAL_HOST = "127.0.0.1"
_LOCAL_URL_HOST = "localhost"
_CRITICAL_CHECKS = {"Python version", "UI script"}
_STREAMLIT_HEALTH_PATH = "/_stcore/health"
_STARTUP_WAIT_SECONDS = 20.0
REPO_ROOT = Path(__file__).resolve().parents[1]
_APP_SCRIPT_CANDIDATES = (
    REPO_ROOT / "scripts" / "local_ui.py",
    REPO_ROOT / "scripts" / "2.local_ui.py",
)


def _resolve_app_script() -> Path | None:
    # Keep backward compatibility with historical script names used in earlier
    # project iterations while preferring the current local_ui entry point.
    for candidate in _APP_SCRIPT_CANDIDATES:
        if candidate.exists():
            return candidate
    return None



def _version_tuple(version_str: str) -> tuple[int, ...]:
    """Turn '1.37.0' into (1, 37, 0)."""
    numbers = []
    for part in version_str.strip().split("."):
        if not part.isdigit():
            break
        numbers.append(int(part))
    return tuple(numbers)


def check_python_version() -> tuple[bool, str]:
    # Operational requirement from report Chapter 4: local environment must be
    # reproducible for demonstration, so hard-fail below minimum version.
    current_version = sys.version_info[:2]

    if current_version >= _MIN_PYTHON:
        return True, f"Python {current_version[0]}.{current_version[1]} ✅"

    return False, (
        f"Python {current_version[0]}.{current_version[1]} is below minimum "
        f"{_MIN_PYTHON[0]}.{_MIN_PYTHON[1]}. Please upgrade to Python 3.10+."
    )


def _check_package_version(
    module_name: str,
    *,
    minimum_version: str | None = None,
    install_hint: str,
) -> tuple[bool, str]:
    """Check whether a package exists and optionally meets a minimum version."""
    # This directly supports the "pre-flight" concept described in the report:
    # catch environment issues before launching the UI workflow.
    try:
        module = __import__(module_name)
    except ImportError:
        return False, f"{module_name} is not installed. Install: {install_hint}"

    version = getattr(module, "__version__", "0.0.0")
    if minimum_version is not None:
        current = _version_tuple(version)
        required = _version_tuple(minimum_version)
        if current < required:
            return False, (
                f"{module_name} {version} is below recommended {minimum_version}. "
                f"Upgrade: {install_hint}"
            )

    return True, f"{module_name} {version} ✅"



def check_streamlit() -> tuple[bool, str]:
    """Return (ok, message) for Streamlit availability and version."""
    return _check_package_version(
        "streamlit",
        minimum_version=_MIN_STREAMLIT,
        install_hint=f"pip install 'streamlit>={_MIN_STREAMLIT}'",
    )


def check_ultralytics() -> tuple[bool, str]:
    """Return (ok, message) for ultralytics import."""
    return _check_package_version(
        "ultralytics",
        install_hint="pip install -r requirements.txt",
    )


def check_app_script() -> tuple[bool, str]:
    """Return (ok, message) for the main UI script presence."""
    app_script = _resolve_app_script()
    if app_script is not None:
        return True, f"UI script found: {app_script.name} ✅"
    missing = " or ".join(str(path) for path in _APP_SCRIPT_CANDIDATES)
    return False, f"UI script not found. Expected one of: {missing}"


def run_all_checks() -> list[dict[str, object]]:
    """Run every pre-flight check and collect the results."""
    # Ordered check execution makes launcher output predictable for reviewers.
    checks = [
        ("Python version", check_python_version),
        ("Streamlit", check_streamlit),
        ("Ultralytics", check_ultralytics),
        ("UI script", check_app_script),
    ]

    results: list[dict[str, object]] = []
    for name, check_function in checks:
        ok, message = check_function()
        results.append({"name": name, "ok": ok, "message": message})
    return results


def _print_check_results(results: list[dict[str, object]]) -> bool:
    """Print all check results and return True only if all passed."""
    all_ok = True

    for result in results:
        ok = bool(result["ok"])
        name = str(result["name"])
        message = str(result["message"])
        status = "✅" if ok else "❌"
        print(f"  {status} {name}: {message}")
        if not ok:
            all_ok = False

    return all_ok


def _has_critical_failures(results: list[dict[str, object]]) -> bool:
    """Return True if any critical check failed."""
    # Non-critical packages can be warned, but missing Python/UI script should
    # stop launch because the demo path cannot proceed.
    for result in results:
        if result["name"] in _CRITICAL_CHECKS and not result["ok"]:
            return True
    return False


# Launch

def build_launch_command(port: int | None = None) -> list[str]:
    """Return the exact command list to launch Streamlit."""
    # Launch via "python -m streamlit" to guarantee current interpreter usage
    # from the active virtual environment.
    port = port or choose_launch_port()
    app_script = _resolve_app_script()
    if app_script is None:
        missing = " or ".join(str(path) for path in _APP_SCRIPT_CANDIDATES)
        raise FileNotFoundError(f"UI script not found. Expected one of: {missing}")
    return [
        sys.executable,
        "-m",
        "streamlit",
        "run",
        str(app_script),
        "--server.address",
        _LOCAL_HOST,
        "--server.port",
        str(port),
        "--server.headless",
        "true",
        "--browser.gatherUsageStats",
        "false",
    ]


def _is_port_available(port: int, *, host: str = _LOCAL_HOST) -> bool:
    """Return True when *port* is currently bindable on *host*."""
    with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as sock:
        sock.setsockopt(socket.SOL_SOCKET, socket.SO_REUSEADDR, 1)
        try:
            sock.bind((host, port))
        except OSError:
            return False
    return True


def choose_launch_port(preferred_port: int = _PREFERRED_PORT) -> int:
    """Use the preferred Streamlit port only, keeping the final demo URL stable."""
    # Fixed-port behavior is chosen for presentation consistency in report/demo.
    if _is_port_available(preferred_port):
        return preferred_port
    raise RuntimeError(
        f"Port {preferred_port} is already in use on localhost. Stop the existing process on {preferred_port} and try again."
    )


def build_launch_url(port: int) -> str:
    """Return the exact local URL that will be used for launch."""
    return f"http://{_LOCAL_URL_HOST}:{port}"


def _url_candidates(port: int) -> list[str]:
    return [
        f"http://{_LOCAL_URL_HOST}:{port}",
        f"http://{_LOCAL_HOST}:{port}",
    ]


def _http_ready(url: str, *, timeout_seconds: float = 1.5) -> bool:
    for candidate in (url + _STREAMLIT_HEALTH_PATH, url):
        try:
            with urllib.request.urlopen(candidate, timeout=timeout_seconds) as response:
                status = getattr(response, "status", 200)
                if 200 <= int(status) < 500:
                    return True
        except (urllib.error.URLError, TimeoutError, ValueError):
            continue
    return False


def _wait_until_ready(port: int, *, timeout_seconds: float) -> str | None:
    # Poll both localhost and loopback forms, because browser/OS resolution can
    # differ even though both refer to the same local service.
    deadline = time.monotonic() + timeout_seconds
    while time.monotonic() < deadline:
        for url in _url_candidates(port):
            if _http_ready(url):
                return url
        time.sleep(0.5)
    return None


def _open_browser(url: str) -> None:
    try:
        webbrowser.open(url, new=1, autoraise=True)
    except Exception:
        pass


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    """Parse CLI flags for the launcher."""
    parser = argparse.ArgumentParser(description="QueueFlow local UI launcher")
    parser.add_argument(
        "--check",
        action="store_true",
        help="Run pre-flight checks only; do not launch Streamlit.",
    )
    return parser.parse_args(argv)


def main() -> int:
    """Validate environment, print command, and launch."""
    args = parse_args()

    print("[QueueFlow] Pre-flight checks...")
    results = run_all_checks()
    all_ok = _print_check_results(results)

    if args.check:
        print()
        if all_ok:
            print("[QueueFlow] All checks passed (dry-run mode).")
            return 0
        print("[QueueFlow] Some checks failed. Fix the issues above.")
        return 1

    if not all_ok:
        if _has_critical_failures(results):
            print("\n[QueueFlow] Critical check(s) failed. Cannot launch.")
            return 1
        print("\n[QueueFlow] Non-critical warnings above. Launching anyway...")

    launch_port = _PREFERRED_PORT
    launch_url = build_launch_url(launch_port)

    if not _is_port_available(launch_port):
        ready_url = _wait_until_ready(launch_port, timeout_seconds=2.0)
        if ready_url is not None:
            print(f"\n[QueueFlow] Existing UI detected on: {ready_url}")
            print("[QueueFlow] Reusing the running server on port 8501.")
            _open_browser(ready_url)
            return 0
        print(
            f"\n[QueueFlow] Port {launch_port} is already in use, but no QueueFlow UI responded on that port. "
            "Please stop the other process on 8501 and try again."
        )
        return 1

    cmd = build_launch_command(launch_port)
    print(f"\n[QueueFlow] Command:\n  {' '.join(cmd)}\n")
    print(f"[QueueFlow] Local URL: {launch_url}")
    print("[QueueFlow] Starting UI and waiting for the page to become ready...")
    print("[QueueFlow] Press Ctrl+C to stop.\n")

    process = subprocess.Popen(cmd, cwd=str(REPO_ROOT))
    try:
        ready_url = _wait_until_ready(launch_port, timeout_seconds=_STARTUP_WAIT_SECONDS)
        if ready_url is not None:
            print(f"[QueueFlow] UI is ready at: {ready_url}")
            print("[QueueFlow] Opening the page in your default browser...")
            _open_browser(ready_url)
        else:
            print("[QueueFlow] UI is still starting. If the page does not open, visit http://localhost:8501 manually.")
        return process.wait()
    except KeyboardInterrupt:
        process.terminate()
        try:
            return process.wait(timeout=5)
        except subprocess.TimeoutExpired:
            process.kill()
            return process.wait()

if __name__ == "__main__":
    raise SystemExit(main())
