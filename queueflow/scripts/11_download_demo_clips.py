#!/usr/bin/env python3

from __future__ import annotations

import argparse
import hashlib
import json
from dataclasses import dataclass
from datetime import date
from pathlib import Path
from typing import Any
from urllib.request import Request, urlopen


@dataclass(frozen=True)
class DemoClip:
    video_id: str
    url: str
    license: str
    source: str
    suggested_filename: str


DEMO_CLIPS: dict[str, DemoClip] = {
    "voa_queue": DemoClip(
        video_id="voa_queue",
        url="https://upload.wikimedia.org/wikipedia/commons/1/14/Venezuelans_queuing_at_banks_in_Caracas.webm",
        license="Public domain (VOA/USGov) — see Wikimedia Commons file page",
        source="Wikimedia Commons",
        suggested_filename="voa_queue.webm",
    ),
    "flying_tiger": DemoClip(
        video_id="flying_tiger",
        url="https://upload.wikimedia.org/wikipedia/commons/4/48/Jubileum_Flying_Tiger_zorgt_voor_enorme_drukte_Burchtstraat.webm",
        license="CC BY 3.0 — see Wikimedia Commons file page (attribution required)",
        source="Wikimedia Commons",
        suggested_filename="flying_tiger.webm",
    ),
}


def _repo_root() -> Path:
    # scripts/<this_file>.py -> repo root is parent of scripts/
    return Path(__file__).resolve().parents[1]


def _sha256(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(1024 * 1024), b""):
            h.update(chunk)
    return h.hexdigest()


def _download(url: str, dest_path: Path) -> None:
    dest_path.parent.mkdir(parents=True, exist_ok=True)

    req = Request(
        url,
        headers={
            # Wikimedia may return 403 to requests without a UA.
            "User-Agent": "QueueFlowDemoDownloader/1.0 (+https://github.com/) Python-urllib",
            "Accept": "*/*",
        },
    )

    with urlopen(req) as resp:
        total_written = 0
        tmp_path = dest_path.with_suffix(dest_path.suffix + ".part")
        with tmp_path.open("wb") as f:
            while True:
                chunk = resp.read(1024 * 1024)
                if not chunk:
                    break
                f.write(chunk)
                total_written += len(chunk)

    tmp_path.replace(dest_path)
    print(f"[QueueFlow] Downloaded: {dest_path} ({total_written} bytes)")


def _try_opencv_open(video_path: Path) -> bool:
    try:
        import cv2  # type: ignore
    except Exception:
        print(
            "[QueueFlow] Note: OpenCV (cv2) is not available; skipping WebM decode check.\n"
            "           If QC later fails to open this WebM, install ffmpeg or use an MP4 demo clip (see docs/demo_assets.md)."
        )
        return True

    cap = cv2.VideoCapture(str(video_path))
    if not cap.isOpened():
        print(
            "[QueueFlow] WARNING: OpenCV could not open the downloaded WebM.\n"
            "           Your OpenCV build may not decode WebM.\n"
            "           Next steps: install ffmpeg (recommended) or use an MP4 demo clip (see docs/demo_assets.md)."
        )
        return False

    ok, _ = cap.read()
    cap.release()
    if not ok:
        print(
            "[QueueFlow] WARNING: OpenCV opened the file but could not read frames.\n"
            "           Your OpenCV build may not decode WebM.\n"
            "           Next steps: install ffmpeg (recommended) or use an MP4 demo clip (see docs/demo_assets.md)."
        )
        return False

    print("[QueueFlow] OpenCV decode check: OK")
    return True


def _write_manifest(manifest_path: Path, entry: dict[str, Any]) -> None:
    manifest_path.parent.mkdir(parents=True, exist_ok=True)
    manifest_path.write_text(json.dumps(entry, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")


def main() -> int:
    parser = argparse.ArgumentParser(description="Download QueueFlow public demo clips (license-safe).")
    parser.add_argument(
        "--video_id",
        default="voa_queue",
        choices=sorted(DEMO_CLIPS.keys()),
        help="Which demo clip to download (default: voa_queue).",
    )
    args = parser.parse_args()

    clip = DEMO_CLIPS[args.video_id]

    root = _repo_root()
    raw_dir = root / "data" / "raw_videos"
    dest_path = raw_dir / clip.suggested_filename
    manifest_path = raw_dir / "demo_manifest.json"

    if dest_path.exists():
        print(f"[QueueFlow] Exists, skipping download: {dest_path}")
    else:
        print(f"[QueueFlow] Downloading {clip.video_id} from: {clip.url}")
        _download(clip.url, dest_path)

    sha = _sha256(dest_path)
    _try_opencv_open(dest_path)

    entry = {
        "video_id": clip.video_id,
        "filename": str(dest_path.relative_to(root)).replace("\\\\", "/"),
        "source": clip.url,
        "license": clip.license,
        "retrieved_at": date.today().isoformat(),
    }
    _write_manifest(manifest_path, entry)
    print(f"[QueueFlow] Wrote manifest: {manifest_path}")

    return 0


if __name__ == "__main__":
    raise SystemExit(main())
