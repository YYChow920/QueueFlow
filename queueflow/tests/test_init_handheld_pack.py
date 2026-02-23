from __future__ import annotations

from pathlib import Path

from utils.handheld_pack import init_handheld_pack


def test_init_handheld_pack_generates_configs_and_manifest(tmp_path: Path) -> None:
    repo_root = tmp_path
    input_dir = tmp_path / "data" / "raw_videos" / "oceanpark_real"
    input_dir.mkdir(parents=True, exist_ok=True)

    # Dummy filenames only (no decoding required)
    (input_dir / "Clip A.MP4").write_bytes(b"")
    (input_dir / "clip_a.mp4").write_bytes(b"")
    (input_dir / "clip-b.webm").write_bytes(b"")

    manifest_path, cfg_dir, out_root = init_handheld_pack(
        repo_root=repo_root,
        input_dir=input_dir,
        pack_id="oceanpark_handheld_test",
        mode="both",
    )

    assert cfg_dir.exists()
    assert out_root.exists() is False  # only created at runtime by pipelines
    assert manifest_path.exists()

    manifest_text = manifest_path.read_text(encoding="utf-8")
    assert "clip_id,config_path,mode,notes" in manifest_text

    # Config paths in manifest are repo-relative (no absolute paths)
    for line in manifest_text.splitlines()[1:]:
        if not line.strip():
            continue
        parts = line.split(",")
        assert len(parts) >= 3
        config_path = parts[1]
        assert not config_path.startswith("/")
        assert config_path.startswith("configs/handheld_real/")

    # At least one generated config has the placeholder comment
    cfg_files = list(cfg_dir.glob("*.yaml"))
    assert cfg_files
    sample = cfg_files[0].read_text(encoding="utf-8")
    assert "FULL_FRAME_DEFAULT" in sample
    assert "save_raw_frames: false" in sample
