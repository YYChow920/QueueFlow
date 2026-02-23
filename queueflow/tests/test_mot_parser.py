from __future__ import annotations

from pathlib import Path

from mot.mot17 import read_gt, read_mot_txt


def test_read_mot_txt_accepts_7_cols_and_pads(tmp_path: Path) -> None:
    p = tmp_path / "det.txt"
    p.write_text("1, -1, 10, 20, 30, 40, 0.9\n", encoding="utf-8")

    df = read_mot_txt(p)
    assert df.columns[:10] == ["frame", "id", "x", "y", "w", "h", "conf", "X", "Y", "Z"]
    assert len(df) == 1

    r = df.rows[0]
    assert isinstance(r["frame"], int)
    assert isinstance(r["id"], int)
    assert isinstance(r["x"], float)
    assert r["X"] == -1.0 and r["Y"] == -1.0 and r["Z"] == -1.0


def test_read_mot_txt_accepts_10_cols(tmp_path: Path) -> None:
    p = tmp_path / "det.txt"
    p.write_text("2, 7, 1, 2, 3, 4, 0.5, -1, -1, -1\n", encoding="utf-8")

    df = read_mot_txt(p)
    assert len(df) == 1
    r = df.rows[0]
    assert r["frame"] == 2
    assert r["id"] == 7
    assert r["conf"] == 0.5


def test_read_gt_filters_conf_flag(tmp_path: Path) -> None:
    seq = tmp_path / "MOT17-02-SDP"
    (seq / "gt").mkdir(parents=True)
    (seq / "det").mkdir(parents=True)

    # seqinfo not required for read_gt
    (seq / "gt" / "gt.txt").write_text(
        "1, 1, 0, 0, 10, 10, 1, -1, -1, -1\n"
        "1, 2, 0, 0, 10, 10, 0, -1, -1, -1\n",
        encoding="utf-8",
    )
    (seq / "det" / "det.txt").write_text("1, -1, 0, 0, 10, 10, 0.9, -1, -1, -1\n", encoding="utf-8")

    gt = read_gt(seq)
    assert len(gt) == 1
    assert gt.rows[0]["id"] == 1
