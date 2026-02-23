from __future__ import annotations

import pytest

from solutions_backend.ultra_solutions import (
    deltas_from_cumulative,
    occupancy_from_boxes_centroids_in_polygon,
    region_dict_from_roi_polygon,
)


def test_deltas_from_cumulative_basic() -> None:
    assert deltas_from_cumulative([0, 0, 1, 1, 3]) == [0, 0, 1, 0, 2]


def test_deltas_from_cumulative_clamps_negative_jumps() -> None:
    # Defensive: counters should be monotonic, but clamp anyway.
    assert deltas_from_cumulative([5, 3, 10]) == [5, 0, 7]


def test_region_dict_from_roi_polygon_rounds_and_names() -> None:
    roi = [(0.2, 1.8), (10.0, 2.2), (10.49, 20.51)]
    out = region_dict_from_roi_polygon(roi, name="my_roi")
    assert list(out.keys()) == ["my_roi"]
    assert out["my_roi"] == [(0, 2), (10, 2), (10, 21)]


def test_region_dict_requires_min_points() -> None:
    with pytest.raises(ValueError):
        region_dict_from_roi_polygon([(0.0, 0.0), (1.0, 1.0)])


def test_occupancy_from_boxes_centroids_in_polygon_counts_inside() -> None:
    # Square ROI from (0,0) to (10,10)
    roi = [(0, 0), (10, 0), (10, 10), (0, 10)]
    # Box1 centroid at (5,5) inside; Box2 centroid at (15,5) outside
    boxes = [
        [4, 4, 6, 6],
        [14, 4, 16, 6],
    ]
    assert occupancy_from_boxes_centroids_in_polygon(boxes, roi) == 1


def test_occupancy_from_boxes_centroids_in_polygon_empty_is_zero() -> None:
    roi = [(0, 0), (10, 0), (10, 10), (0, 10)]
    assert occupancy_from_boxes_centroids_in_polygon([], roi) == 0
