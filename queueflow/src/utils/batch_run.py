from __future__ import annotations

import csv
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import yaml


@dataclass(frozen=True)
class BatchRunItem:
    clip_id: str
    config_path: Path
    pipeline: str  # standard|solutions|both
    max_seconds: float | None = None


def parse_batch_manifest_csv(path: Path) -> list[BatchRunItem]:
    rows: list[BatchRunItem] = []
    with path.open("r", encoding="utf-8", newline="") as f:
        reader = csv.DictReader(f)
        if reader.fieldnames is None:
            raise ValueError("manifest has no header")

        for i, r in enumerate(reader):
            config_raw = (r.get("config_path") or "").strip()
            if not config_raw:
                raise ValueError(f"row {i+2}: missing config_path")

            clip_id = (r.get("clip_id") or "").strip()
            if not clip_id:
                clip_id = Path(config_raw).stem

            pipeline_raw = (r.get("pipeline") or r.get("mode") or "standard").strip().lower()
            if pipeline_raw not in {"standard", "solutions", "both"}:
                raise ValueError(f"row {i+2}: pipeline/mode must be standard|solutions|both")

            max_seconds = None
            max_raw = (r.get("max_seconds") or "").strip()
            if max_raw:
                try:
                    max_seconds = float(max_raw)
                except ValueError as e:  # noqa: PERF203
                    raise ValueError(f"row {i+2}: max_seconds must be a number") from e

            rows.append(
                BatchRunItem(
                    clip_id=clip_id,
                    config_path=Path(config_raw),
                    pipeline=pipeline_raw,
                    max_seconds=max_seconds,
                )
            )

    if not rows:
        raise ValueError("manifest has no data rows")
    return rows


def read_config_paths_from_yaml(config_path: Path, *, repo_root: Path) -> tuple[Path, Path]:
    raw = yaml.safe_load(config_path.read_text(encoding="utf-8"))
    if not isinstance(raw, dict):
        raise ValueError("config must be a YAML mapping")
    input_video_path = Path(str(raw["input_video_path"]))
    output_dir = Path(str(raw["output_dir"]))

    if not input_video_path.is_absolute():
        input_video_path = (repo_root / input_video_path).resolve()
    if not output_dir.is_absolute():
        output_dir = (repo_root / output_dir).resolve()

    return input_video_path, output_dir


def derive_standard_artifacts(*, config_path: Path, repo_root: Path) -> dict[str, Any]:
    input_video_path, output_dir = read_config_paths_from_yaml(config_path, repo_root=repo_root)
    video_id = input_video_path.stem

    metrics_csv = (output_dir / f"metrics_{video_id}.csv").resolve()
    report_md = (output_dir / f"report_{video_id}.md").resolve()
    preview_mp4 = (output_dir / f"preview_{video_id}.mp4").resolve()
    latency_json = (output_dir / "eval" / f"latency_profile_{video_id}.json").resolve()

    return {
        "input_video_path": input_video_path,
        "output_dir": output_dir,
        "video_id": video_id,
        "metrics_csv": metrics_csv,
        "report_md": report_md,
        "preview_mp4": preview_mp4,
        "latency_json": latency_json,
    }
