from __future__ import annotations

from dataclasses import dataclass


@dataclass(frozen=True)
class MotChallengeRow:
    frame: int
    track_id: int
    bb_left: float
    bb_top: float
    bb_width: float
    bb_height: float
    conf: float
    X: float = -1.0
    Y: float = -1.0
    Z: float = -1.0


def format_mot_challenge_row(row: MotChallengeRow) -> str:
    """Format a MOTChallenge row as a 10-column CSV line.

    Required 10 columns:
      frame,id,bb_left,bb_top,bb_width,bb_height,conf,X,Y,Z

    TrackEval expects 10 values per line.
    """
    return (
        f"{int(row.frame)},"
        f"{int(row.track_id)},"
        f"{float(row.bb_left):.3f},"
        f"{float(row.bb_top):.3f},"
        f"{float(row.bb_width):.3f},"
        f"{float(row.bb_height):.3f},"
        f"{float(row.conf):.6f},"
        f"{float(row.X):.1f},"
        f"{float(row.Y):.1f},"
        f"{float(row.Z):.1f}"
    )
