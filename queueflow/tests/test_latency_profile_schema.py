from __future__ import annotations

from pathlib import Path

from utils.latency_profile import LatencyBreakdown, build_latency_profile_payload


def test_latency_profile_payload_has_expected_fields(tmp_path: Path) -> None:
    payload = build_latency_profile_payload(
        config_path=tmp_path / "cfg.yaml",
        input_video_path=tmp_path / "vid.mp4",
        processed_frames=10,
        elapsed_s=1.25,
        effective_fps=8.0,
        breakdown=LatencyBreakdown(
            decode_resize_ms=100.0,
            detect_ms=200.0,
            track_ms=50.0,
            postprocess_ms=25.0,
        ),
        notes="test",
    )

    assert payload["version"] == 1
    assert payload["processed_frames"] == 10
    assert "breakdown_ms_total" in payload
    assert "breakdown_ms_per_frame" in payload
    assert payload["breakdown_ms_total"]["detect"] == 200.0
    assert payload["breakdown_ms_per_frame"]["track"] == 5.0
