from __future__ import annotations

import importlib.util
import sys
import urllib.error
from pathlib import Path


def _load_downloader_module() -> object:
    # scripts/ is not a python package; load by file path.
    root = Path(__file__).resolve().parents[1]
    path = (root / "scripts" / "13_download_mot17_labels.py").resolve()
    spec = importlib.util.spec_from_file_location("qf_mot17_downloader", path)
    assert spec is not None and spec.loader is not None
    mod = importlib.util.module_from_spec(spec)
    # Ensure module is registered so dataclasses can resolve string annotations.
    sys.modules[spec.name] = mod
    spec.loader.exec_module(mod)
    return mod


def test_build_manifest_schema(tmp_path) -> None:
    dl = _load_downloader_module()
    m = dl.build_manifest(
        download_url="https://motchallenge.net/data/MOT17Labels.zip",
        zip_path=tmp_path / "MOT17Labels.zip",
        extract_root=tmp_path / "extracted",
        sequences_found=["MOT17-02-SDP"],
    )

    assert set(m.keys()) == {
        "download_url",
        "downloaded_at",
        "zip_path",
        "extract_root",
        "sequences_found",
    }
    assert m["download_url"].startswith("https://")
    assert isinstance(m["downloaded_at"], str) and len(m["downloaded_at"]) > 10
    assert isinstance(m["sequences_found"], list)


def test_manual_fallback_message_on_urlerror(capsys, monkeypatch, tmp_path) -> None:
    dl = _load_downloader_module()
    # Ensure urlopen raises; script should print manual fallback guidance.
    def _boom(*args, **kwargs):
        raise urllib.error.URLError("blocked")

    monkeypatch.setattr(dl.urllib.request, "urlopen", _boom)

    rc = dl.main(
        [
            "--mot-root",
            str(tmp_path / "mot17"),
            "--timeout-s",
            "1",
            "--force",
        ]
    )
    assert rc == 2

    out = capsys.readouterr().out
    assert "Manual fallback" in out
    assert "Get files (no img) only" in out
    assert "--local-zip" in out
