from __future__ import annotations

from mot.mot_challenge import MotChallengeRow, format_mot_challenge_row


def test_mot_challenge_row_has_10_columns() -> None:
    row = MotChallengeRow(
        frame=1,
        track_id=2,
        bb_left=10.0,
        bb_top=20.0,
        bb_width=30.0,
        bb_height=40.0,
        conf=0.9,
    )
    line = format_mot_challenge_row(row)
    parts = line.split(",")
    assert len(parts) == 10
