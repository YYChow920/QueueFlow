#!/usr/bin/env python3
from __future__ import annotations

import subprocess
import sys
from pathlib import Path


def main() -> int:
    repo_root = Path(__file__).resolve().parents[1]
    app_script = repo_root / "scripts/33_local_ui.py"

    cmd = [
        sys.executable,
        "-m",
        "streamlit",
        "run",
        str(app_script),
        "--server.headless",
        "true",
        "--browser.gatherUsageStats",
        "false",
    ]

    print("[QueueFlow] Launching local UI...")
    print("[QueueFlow] Open your browser at the URL shown by Streamlit (typically http://localhost:8501).")
    print("[QueueFlow] Press Ctrl+C to stop.")

    return subprocess.call(cmd, cwd=str(repo_root))


if __name__ == "__main__":
    raise SystemExit(main())
