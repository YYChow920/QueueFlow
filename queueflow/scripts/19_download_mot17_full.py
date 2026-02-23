from __future__ import annotations

import argparse
import json
import sys
import urllib.error
import urllib.request
import zipfile
from dataclasses import dataclass
from datetime import datetime, timezone
from pathlib import Path

DEFAULT_URL = "https://motchallenge.net/data/MOT17.zip"
DEFAULT_USER_AGENT = "QueueFlow/1.0 (MOT17 full images downloader; https://motchallenge.net/)"


@dataclass(frozen=True)
class DownloadResult:
    zip_path: Path
    extract_root: Path
    sequences_found: list[str]


def _repo_root() -> Path:
    return Path(__file__).resolve().parents[1]


def _now_iso() -> str:
    return datetime.now(timezone.utc).isoformat()


def _http_download_stream(url: str, *, dest_path: Path, user_agent: str, timeout_s: int) -> None:
    """Stream a potentially large HTTP download to disk."""
    dest_path.parent.mkdir(parents=True, exist_ok=True)

    req = urllib.request.Request(
        url,
        headers={
            "User-Agent": user_agent,
            "Accept": "application/zip,application/octet-stream;q=0.9,*/*;q=0.8",
        },
        method="GET",
    )

    downloaded = 0
    next_report = 256 * 1024 * 1024  # 256MB
    with urllib.request.urlopen(req, timeout=timeout_s) as resp, dest_path.open("wb") as f:
        while True:
            chunk = resp.read(8 * 1024 * 1024)
            if not chunk:
                break
            f.write(chunk)
            downloaded += len(chunk)
            if downloaded >= next_report:
                mb = downloaded / (1024 * 1024)
                print(f"download_progress_mb={mb:.1f}")
                next_report += 256 * 1024 * 1024

    if not dest_path.exists() or dest_path.stat().st_size <= 0:
        raise RuntimeError("downloaded zero bytes")


def _safe_extract_member(z: zipfile.ZipFile, member: zipfile.ZipInfo, *, extract_dir: Path) -> None:
    # Defend against path traversal.
    target = (extract_dir / member.filename).resolve()
    if not str(target).startswith(str(extract_dir.resolve())):
        raise RuntimeError(f"unsafe zip path: {member.filename}")
    target.parent.mkdir(parents=True, exist_ok=True)
    if member.is_dir():
        target.mkdir(parents=True, exist_ok=True)
        return
    with z.open(member, "r") as src, target.open("wb") as dst:
        while True:
            chunk = src.read(8 * 1024 * 1024)
            if not chunk:
                break
            dst.write(chunk)


def _extract_sequence_only(zip_path: Path, *, extract_dir: Path, sequence: str) -> Path:
    """Extract only train/<sequence>/ subtree (and required files) from a full MOT17 zip."""
    extract_dir.mkdir(parents=True, exist_ok=True)

    wanted_markers = [f"/train/{sequence}/", f"train/{sequence}/"]

    with zipfile.ZipFile(zip_path, "r") as z:
        members = z.infolist()
        wanted: list[zipfile.ZipInfo] = []
        for m in members:
            name = m.filename
            if any(marker in name for marker in wanted_markers):
                wanted.append(m)

        if not wanted:
            raise RuntimeError(
                "zip did not contain expected train/<SEQ>/ entries; verify you downloaded MOT17 full images zip"
            )

        for m in wanted:
            _safe_extract_member(z, m, extract_dir=extract_dir)

    # Determine extract root: find a directory that contains train/<SEQ>/seqinfo.ini
    seqinfo_matches = list(extract_dir.glob(f"**/train/{sequence}/seqinfo.ini"))
    if not seqinfo_matches:
        raise RuntimeError("extraction completed but train/<SEQ>/seqinfo.ini not found")

    # .../<root>/train/<SEQ>/seqinfo.ini -> root is parents[2]
    return seqinfo_matches[0].resolve().parents[2]


def _scan_sequences(extract_root: Path) -> list[str]:
    train_dir = extract_root / "train"
    if not train_dir.exists():
        return []

    seqs: list[str] = []
    for seq_dir in sorted(train_dir.iterdir()):
        if not seq_dir.is_dir():
            continue
        if (
            (seq_dir / "seqinfo.ini").exists()
            and (seq_dir / "img1").exists()
            and (seq_dir / "gt" / "gt.txt").exists()
        ):
            seqs.append(seq_dir.name)
    return seqs


def build_manifest(*, download_url: str, zip_path: Path | None, extract_root: Path, sequences_found: list[str]) -> dict:
    root = _repo_root()

    def _rel(p: Path) -> str:
        try:
            return str(p.resolve().relative_to(root))
        except Exception:
            return str(p)

    payload = {
        "download_url": download_url,
        "downloaded_at": _now_iso(),
        "extract_root": _rel(extract_root),
        "sequences_available": sequences_found,
    }
    if zip_path is not None:
        payload["zip_path"] = _rel(zip_path)
    return payload


def _write_manifest(manifest_path: Path, manifest: dict) -> None:
    manifest_path.parent.mkdir(parents=True, exist_ok=True)
    manifest_path.write_text(json.dumps(manifest, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")


def _print_manual_fallback(*, url: str, zip_dest: Path) -> None:
    print("\nDownload failed (network/403/timeout). Manual fallback (compliant):")
    print(f"1) Open MOT17 data page: {url}")
    print("2) Click 'Get all data' (MOT17.zip, ~5.5 GB)")
    print(f"3) Place the zip at: {zip_dest}")
    print("4) Re-run:")
    print(f"   python scripts/19_download_mot17_full.py --local-zip {zip_dest} --sequence MOT17-02-SDP")


def _verify_sequence_tree(extract_root: Path, sequence: str) -> None:
    seq_dir = (extract_root / "train" / sequence).resolve()
    missing: list[str] = []
    if not (seq_dir / "seqinfo.ini").exists():
        missing.append("seqinfo.ini")
    if not (seq_dir / "img1").exists():
        missing.append("img1/")
    if not (seq_dir / "gt" / "gt.txt").exists():
        missing.append("gt/gt.txt")

    if missing:
        raise RuntimeError(f"extracted sequence missing required files: {sequence} missing {missing} (at {seq_dir})")


def download_and_prepare(
    *,
    mot_root: Path,
    sequence: str,
    url: str,
    user_agent: str,
    timeout_s: int,
    local_zip: Path | None,
    keep_zip: bool,
    force: bool,
) -> DownloadResult:
    zip_path = (mot_root / "MOT17.zip").resolve()
    extract_dir = (mot_root / "extracted").resolve()

    if local_zip is not None:
        zip_path = local_zip.resolve()

    if local_zip is None:
        if zip_path.exists() and zip_path.stat().st_size > 0 and not force:
            pass
        else:
            _http_download_stream(url, dest_path=zip_path, user_agent=user_agent, timeout_s=timeout_s)

    if not zip_path.exists() or zip_path.stat().st_size <= 0:
        raise FileNotFoundError(f"zip not found or empty: {zip_path}")

    extract_root = _extract_sequence_only(zip_path, extract_dir=extract_dir, sequence=sequence)
    _verify_sequence_tree(extract_root, sequence)

    seqs = _scan_sequences(extract_root)
    if not seqs:
        # Still accept single-seq extraction.
        seqs = [sequence]

    if local_zip is None and (not keep_zip):
        try:
            zip_path.unlink(missing_ok=True)
        except Exception:
            pass

    return DownloadResult(zip_path=zip_path, extract_root=extract_root, sequences_found=seqs)


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Download and extract MOT17 full images (scoped to a sequence)")
    parser.add_argument("--sequence", default="MOT17-02-SDP")
    parser.add_argument("--mot_root", default="data/raw_datasets/mot17_full/", help="Destination root")
    parser.add_argument("--url", default=DEFAULT_URL, help="Official MOTChallenge download URL")
    parser.add_argument("--user-agent", default=DEFAULT_USER_AGENT, help="HTTP User-Agent header")
    parser.add_argument("--timeout-s", type=int, default=120)
    parser.add_argument("--local-zip", default=None, help="Use a locally downloaded zip instead of HTTP")
    parser.add_argument("--keep_zip", action="store_true", help="Keep the downloaded zip on disk")
    parser.add_argument("--force", action="store_true", help="Force re-download even if zip exists")
    args = parser.parse_args(argv)

    seq = str(args.sequence)
    mot_root = Path(args.mot_root).resolve()
    local_zip = Path(args.local_zip).resolve() if args.local_zip else None

    manifest_path = (mot_root / "manifest.json").resolve()

    try:
        result = download_and_prepare(
            mot_root=mot_root,
            sequence=seq,
            url=str(args.url),
            user_agent=str(args.user_agent),
            timeout_s=int(args.timeout_s),
            local_zip=local_zip,
            keep_zip=bool(args.keep_zip),
            force=bool(args.force),
        )
    except (urllib.error.URLError, TimeoutError) as e:
        _print_manual_fallback(url=str(args.url), zip_dest=(mot_root / "MOT17.zip").resolve())
        print(f"error: {e}")
        return 2
    except Exception as e:
        _print_manual_fallback(url=str(args.url), zip_dest=(mot_root / "MOT17.zip").resolve())
        print(f"error: {e}")
        return 2

    manifest = build_manifest(
        download_url=str(args.url),
        zip_path=(None if (local_zip is None and not args.keep_zip) else result.zip_path),
        extract_root=result.extract_root,
        sequences_found=result.sequences_found,
    )
    _write_manifest(manifest_path, manifest)

    print("download_ok")
    print(f"sequence={seq}")
    print(f"mot_root={mot_root}")
    print(f"extract_root={result.extract_root}")
    print(f"manifest={manifest_path}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
