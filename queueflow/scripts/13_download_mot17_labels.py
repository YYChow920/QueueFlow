from __future__ import annotations

import argparse
import json
import sys
import time
import urllib.error
import urllib.request
import zipfile
from dataclasses import dataclass
from datetime import datetime, timezone
from pathlib import Path


DEFAULT_URL = "https://motchallenge.net/data/MOT17Labels.zip"
DEFAULT_USER_AGENT = "QueueFlow/1.0 (MOT17 labels-only downloader; https://motchallenge.net/)"


@dataclass(frozen=True)
class DownloadResult:
    zip_path: Path
    extract_root: Path
    sequences_found: list[str]


def _repo_root() -> Path:
    return Path(__file__).resolve().parents[1]


def _now_iso() -> str:
    return datetime.now(timezone.utc).isoformat()


def _http_download(url: str, *, dest_path: Path, user_agent: str, timeout_s: int) -> None:
    dest_path.parent.mkdir(parents=True, exist_ok=True)

    req = urllib.request.Request(
        url,
        headers={
            "User-Agent": user_agent,
            "Accept": "application/zip,application/octet-stream;q=0.9,*/*;q=0.8",
        },
        method="GET",
    )

    with urllib.request.urlopen(req, timeout=timeout_s) as resp:
        # Follow-redirect is handled by urllib by default.
        data = resp.read()

    if not data:
        raise RuntimeError("downloaded zero bytes")

    dest_path.write_bytes(data)


def _extract_zip(zip_path: Path, *, extract_dir: Path) -> Path:
    extract_dir.mkdir(parents=True, exist_ok=True)
    with zipfile.ZipFile(zip_path, "r") as z:
        z.extractall(extract_dir)

    # Determine extract root: find a directory containing 'train/'
    candidates = [extract_dir] + [p for p in extract_dir.iterdir() if p.is_dir()]
    for c in candidates:
        if (c / "train").exists() and (c / "train").is_dir():
            return c
    return extract_dir


def _scan_sequences(extract_root: Path) -> list[str]:
    train_dir = extract_root / "train"
    if not train_dir.exists():
        return []

    seqs: list[str] = []
    for seq_dir in sorted(train_dir.iterdir()):
        if not seq_dir.is_dir():
            continue
        if (seq_dir / "seqinfo.ini").exists() and (seq_dir / "gt" / "gt.txt").exists() and (seq_dir / "det" / "det.txt").exists():
            seqs.append(seq_dir.name)
    return seqs


def build_manifest(*, download_url: str, zip_path: Path, extract_root: Path, sequences_found: list[str]) -> dict:
    root = _repo_root()
    def _rel(p: Path) -> str:
        try:
            return str(p.resolve().relative_to(root))
        except Exception:
            return str(p)

    return {
        "download_url": download_url,
        "downloaded_at": _now_iso(),
        "zip_path": _rel(zip_path),
        "extract_root": _rel(extract_root),
        "sequences_found": sequences_found,
    }


def _write_manifest(manifest_path: Path, manifest: dict) -> None:
    manifest_path.parent.mkdir(parents=True, exist_ok=True)
    manifest_path.write_text(json.dumps(manifest, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")


def _print_manual_fallback(*, url: str, zip_dest: Path) -> None:
    print("\nDownload failed (network/403/timeout). Manual fallback (compliant):")
    print(f"1) Open MOT17 data page: {url}")
    print("2) Click 'Get files (no img) only' (MOT17Labels.zip)")
    print(f"3) Place the zip at: {zip_dest}")
    print("4) Re-run:")
    print(f"   python scripts/13_download_mot17_labels.py --local-zip {zip_dest}")


def download_and_prepare(
    *,
    mot_root: Path,
    url: str,
    user_agent: str,
    timeout_s: int,
    local_zip: Path | None,
    skip_download: bool,
    force: bool,
) -> DownloadResult:
    zip_path = (mot_root / "MOT17Labels.zip").resolve()
    extract_dir = (mot_root / "extracted").resolve()

    if local_zip is not None:
        zip_path = local_zip.resolve()

    if not skip_download and local_zip is None:
        if zip_path.exists() and zip_path.stat().st_size > 0 and not force:
            pass
        else:
            _http_download(url, dest_path=zip_path, user_agent=user_agent, timeout_s=timeout_s)

    if not zip_path.exists() or zip_path.stat().st_size <= 0:
        raise FileNotFoundError(f"zip not found or empty: {zip_path}")

    extract_root = _extract_zip(zip_path, extract_dir=extract_dir)
    sequences = _scan_sequences(extract_root)
    if not sequences:
        raise RuntimeError(
            "extracted dataset tree does not look like MOT17 labels-only (missing train/<SEQ>/{seqinfo.ini,gt/gt.txt,det/det.txt})"
        )

    return DownloadResult(zip_path=zip_path, extract_root=extract_root, sequences_found=sequences)


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Download and extract MOT17 labels-only (no images) dataset")
    parser.add_argument("--mot-root", default="data/raw_datasets/mot17_noimg/", help="Destination root")
    parser.add_argument("--url", default=DEFAULT_URL, help="Official MOTChallenge download URL")
    parser.add_argument("--user-agent", default=DEFAULT_USER_AGENT, help="HTTP User-Agent header")
    parser.add_argument("--timeout-s", type=int, default=60)
    parser.add_argument("--local-zip", default=None, help="Use a locally downloaded zip instead of HTTP")
    parser.add_argument("--skip-download", action="store_true", help="Skip HTTP download step")
    parser.add_argument("--force", action="store_true", help="Force re-download even if zip exists")
    args = parser.parse_args(argv)

    mot_root = (Path(args.mot_root)).resolve()
    local_zip = Path(args.local_zip).resolve() if args.local_zip else None

    manifest_path = (mot_root / "manifest.json").resolve()

    try:
        result = download_and_prepare(
            mot_root=mot_root,
            url=str(args.url),
            user_agent=str(args.user_agent),
            timeout_s=int(args.timeout_s),
            local_zip=local_zip,
            skip_download=bool(args.skip_download),
            force=bool(args.force),
        )
    except (urllib.error.URLError, TimeoutError) as e:
        _print_manual_fallback(url=str(args.url), zip_dest=(mot_root / "MOT17Labels.zip").resolve())
        print(f"error: {e}")
        return 2
    except Exception as e:
        # Still provide manual fallback guidance.
        _print_manual_fallback(url=str(args.url), zip_dest=(mot_root / "MOT17Labels.zip").resolve())
        print(f"error: {e}")
        return 2

    # Verify at minimum MOT17-02-SDP exists (acceptance sequence)
    required = "MOT17-02-SDP"
    if required not in result.sequences_found:
        print(f"warning: required sequence not found in extracted set: {required}")

    manifest = build_manifest(
        download_url=str(args.url),
        zip_path=result.zip_path,
        extract_root=result.extract_root,
        sequences_found=result.sequences_found,
    )
    _write_manifest(manifest_path, manifest)

    print("download_ok")
    print(f"mot_root={mot_root}")
    print(f"zip_path={result.zip_path}")
    print(f"extract_root={result.extract_root}")
    print(f"sequences_found={len(result.sequences_found)}")
    print(f"manifest={manifest_path}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
