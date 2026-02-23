from __future__ import annotations

import configparser
import math
from dataclasses import dataclass
from pathlib import Path
from typing import Iterable


MOT_BASE_COLUMNS = ["frame", "id", "x", "y", "w", "h", "conf", "X", "Y", "Z"]


@dataclass(frozen=True)
class MotDataFrame:
    """A tiny, dependency-free 'DataFrame' for MOT tables.

    This is intentionally minimal to keep QueueFlow free of heavy dataframe deps.
    Rows are dicts keyed by column name.
    """

    columns: list[str]
    rows: list[dict[str, object]]

    def __len__(self) -> int:
        return len(self.rows)

    def filter_rows(self, pred) -> "MotDataFrame":
        return MotDataFrame(columns=self.columns, rows=[r for r in self.rows if pred(r)])

    def select(self, cols: list[str]) -> "MotDataFrame":
        missing = [c for c in cols if c not in self.columns]
        if missing:
            raise KeyError(f"missing columns: {missing}")
        return MotDataFrame(columns=cols, rows=[{c: r.get(c) for c in cols} for r in self.rows])


def read_seqinfo(seq_dir: Path) -> dict[str, int | float]:
    """Read MOT17 seqinfo.ini values.

    Returns keys: imWidth, imHeight, frameRate, seqLength
    """
    seqinfo_path = (Path(seq_dir) / "seqinfo.ini").resolve()
    if not seqinfo_path.exists():
        raise FileNotFoundError(f"seqinfo.ini not found: {seqinfo_path}")

    cp = configparser.ConfigParser()
    cp.read(seqinfo_path, encoding="utf-8")
    if "Sequence" not in cp:
        raise ValueError(f"missing [Sequence] section in {seqinfo_path}")

    s = cp["Sequence"]
    out: dict[str, int | float] = {}

    def _get_int(key: str) -> int:
        if key not in s:
            raise ValueError(f"missing {key} in {seqinfo_path}")
        return int(str(s[key]).strip())

    out["imWidth"] = _get_int("imWidth")
    out["imHeight"] = _get_int("imHeight")
    out["frameRate"] = _get_int("frameRate")
    out["seqLength"] = _get_int("seqLength")
    return out


def _is_finite_number(x: float) -> bool:
    return not (math.isnan(x) or math.isinf(x))


def read_mot_txt(path: Path) -> MotDataFrame:
    """Read MOTChallenge txt (CSV lines) into a MotDataFrame.

    Format (typical 10 columns):
      frame, id, bb_left, bb_top, bb_width, bb_height, conf, X, Y, Z

    This parser accepts 7/9/10 columns and pads missing X/Y/Z with -1.
    If more than 10 columns are present, extra columns are preserved as extra_0, extra_1, ...
    """
    path = Path(path).resolve()
    if not path.exists():
        raise FileNotFoundError(f"MOT txt not found: {path}")

    rows: list[dict[str, object]] = []
    extra_count_max = 0

    for raw in path.read_text(encoding="utf-8", errors="replace").splitlines():
        line = raw.strip()
        if not line:
            continue
        parts = [p.strip() for p in line.split(",")]

        if len(parts) in (7, 9, 10):
            pass
        elif len(parts) > 10:
            extra_count_max = max(extra_count_max, len(parts) - 10)
        else:
            raise ValueError(f"Unexpected MOT row column count ({len(parts)}) in {path}: {line[:200]}")

        # Pad to at least 10
        if len(parts) == 7:
            parts = parts + ["-1", "-1", "-1"]
        elif len(parts) == 9:
            parts = parts + ["-1"]
        elif len(parts) < 10:
            parts = parts + ["-1"] * (10 - len(parts))

        base = parts[:10]
        extra = parts[10:]

        frame = int(float(base[0]))
        track_id = int(float(base[1]))
        x = float(base[2])
        y = float(base[3])
        w = float(base[4])
        h = float(base[5])
        conf = float(base[6])
        X = float(base[7])
        Y = float(base[8])
        Z = float(base[9])

        row: dict[str, object] = {
            "frame": frame,
            "id": track_id,
            "x": x,
            "y": y,
            "w": w,
            "h": h,
            "conf": conf,
            "X": X,
            "Y": Y,
            "Z": Z,
        }

        for i, v in enumerate(extra):
            row[f"extra_{i}"] = v
        rows.append(row)

    columns = list(MOT_BASE_COLUMNS)
    if extra_count_max > 0:
        columns += [f"extra_{i}" for i in range(extra_count_max)]

    return MotDataFrame(columns=columns, rows=rows)


def read_gt(seq_dir: Path) -> MotDataFrame:
    """Load gt/gt.txt and keep rows with conf != 0 (valid flag)."""
    seq_dir = Path(seq_dir).resolve()
    df = read_mot_txt(seq_dir / "gt" / "gt.txt")

    def _keep(r: dict[str, object]) -> bool:
        conf = float(r.get("conf", 0.0))
        return conf != 0.0

    return df.filter_rows(_keep)


def read_det(seq_dir: Path) -> MotDataFrame:
    """Load det/det.txt and keep rows with finite conf; clamp negatives to 0."""
    seq_dir = Path(seq_dir).resolve()
    df = read_mot_txt(seq_dir / "det" / "det.txt")

    def _norm(r: dict[str, object]) -> dict[str, object]:
        out = dict(r)
        conf = float(out.get("conf", 0.0))
        if not _is_finite_number(conf):
            conf = 0.0
        if conf < 0.0:
            conf = 0.0
        out["conf"] = conf
        return out

    rows = [_norm(r) for r in df.rows if _is_finite_number(float(r.get("conf", 0.0)))]
    return MotDataFrame(columns=df.columns, rows=rows)


def group_rows_by_frame(df: MotDataFrame) -> dict[int, list[dict[str, object]]]:
    by: dict[int, list[dict[str, object]]] = {}
    for r in df.rows:
        f = int(r["frame"])
        by.setdefault(f, []).append(r)
    return by


def iter_frames(*, seq_length: int) -> Iterable[int]:
    for f in range(1, int(seq_length) + 1):
        yield f
