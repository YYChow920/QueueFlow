from __future__ import annotations

from dataclasses import dataclass


@dataclass(frozen=True)
class Line:
    p1: tuple[float, float]
    p2: tuple[float, float]


def line_side(line: Line, point: tuple[float, float]) -> float:
    (x1, y1), (x2, y2) = line.p1, line.p2
    x, y = point
    # 2D cross product (line vector) x (point vector)
    return (x2 - x1) * (y - y1) - (y2 - y1) * (x - x1)


def crossed_line(
    line: Line,
    prev_point: tuple[float, float],
    curr_point: tuple[float, float],
    *,
    direction: str = "ANY",
    eps: float = 1e-9,
) -> bool:
    direction = direction.upper()
    s1 = line_side(line, prev_point)
    s2 = line_side(line, curr_point)

    # Treat near-zero as no reliable side
    if abs(s1) < eps or abs(s2) < eps:
        # If one point is on the line and the other is clearly on one side,
        # we do not count it as a crossing to avoid double counts.
        return False

    if s1 * s2 >= 0:
        return False

    if direction == "ANY":
        return True
    if direction == "NEG_TO_POS":
        return s1 < 0 and s2 > 0
    if direction == "POS_TO_NEG":
        return s1 > 0 and s2 < 0

    raise ValueError("direction must be ANY, NEG_TO_POS, or POS_TO_NEG")
