from vision.line_counter import Line, crossed_line, line_side


def test_line_side_sign_changes() -> None:
    line = Line((0, 0), (10, 0))  # horizontal, y=0
    assert line_side(line, (5, 1)) != 0
    assert line_side(line, (5, -1)) != 0
    assert line_side(line, (5, 1)) == -line_side(line, (5, -1))


def test_crossed_line_any_direction() -> None:
    line = Line((0, 0), (10, 0))
    assert crossed_line(line, (5, -1), (5, 1), direction="ANY") is True
    assert crossed_line(line, (5, 1), (5, -1), direction="ANY") is True


def test_crossed_line_directional() -> None:
    line = Line((0, 0), (10, 0))
    assert crossed_line(line, (5, -1), (5, 1), direction="NEG_TO_POS") is True
    assert crossed_line(line, (5, 1), (5, -1), direction="NEG_TO_POS") is False
    assert crossed_line(line, (5, 1), (5, -1), direction="POS_TO_NEG") is True
    assert crossed_line(line, (5, -1), (5, 1), direction="POS_TO_NEG") is False
