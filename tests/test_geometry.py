import math
import pytest
from tools.geometry import (
    euclidean_distance, point_aabb_distance, segment_aabb_distance,
    polyline_length, route_min_clearance, segment_inside_bounds,
)


def test_euclidean_distance_3d():
    assert euclidean_distance((0, 0, 0), (2, 3, 6)) == pytest.approx(7.0)


def test_point_box_distance_outside_and_inside():
    lo, hi = (1, 1, 1), (3, 3, 3)
    assert point_aabb_distance((4, 3, 1), lo, hi) == pytest.approx(1.0)
    assert point_aabb_distance((2, 2, 2), lo, hi) == pytest.approx(0.0)


def test_segment_through_box_has_zero_clearance():
    assert segment_aabb_distance((0, 2, 2), (4, 2, 2), (1, 1, 1), (3, 3, 3)) == pytest.approx(0.0, abs=1e-8)


def test_segment_parallel_to_box_has_expected_clearance():
    # Segment runs along x, one metre beyond the box's y face.
    assert segment_aabb_distance((0, 4, 2), (4, 4, 2), (1, 1, 1), (3, 3, 3)) == pytest.approx(1.0, abs=1e-8)


def test_polyline_length_and_route_clearance():
    route = [(0, 0, 0), (3, 0, 0), (3, 4, 0)]
    assert polyline_length(route) == pytest.approx(7.0)
    obstacle = {"min": [1, 2, 1], "max": [2, 3, 2]}
    assert route_min_clearance(route, [obstacle]) == pytest.approx(math.sqrt(2), abs=1e-7)


def test_segment_bounds_uses_endpoints_for_convex_box():
    assert segment_inside_bounds((1, 1, 1), (9, 9, 9), (0, 0, 0), (10, 10, 10))
    assert not segment_inside_bounds((-1, 1, 1), (9, 9, 9), (0, 0, 0), (10, 10, 10))


def test_invalid_dimensions_raise():
    with pytest.raises(ValueError):
        euclidean_distance((0, 0), (1, 1, 1))
