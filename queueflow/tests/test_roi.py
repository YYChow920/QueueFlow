from vision.roi import point_in_polygon


def test_point_in_polygon_simple_square() -> None:
    square = [(0, 0), (10, 0), (10, 10), (0, 10)]
    assert point_in_polygon((5, 5), square) is True
    assert point_in_polygon((0.1, 0.1), square) is True
    assert point_in_polygon((10.1, 5), square) is False


def test_point_in_polygon_edge_is_inside() -> None:
    square = [(0, 0), (10, 0), (10, 10), (0, 10)]
    assert point_in_polygon((0, 5), square) is True
    assert point_in_polygon((10, 5), square) is True
