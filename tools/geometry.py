"""Core 3D geometry utilities for the VAVETEK navigation assessment.

All coordinates and distances are in metres. The drone is modelled as a point.
"""
from __future__ import annotations

import math
from typing import Iterable, Sequence

Point = Sequence[float]


def euclidean_distance(a: Point, b: Point) -> float:
    """Return the 3D Euclidean distance between two points."""
    if len(a) != 3 or len(b) != 3:
        raise ValueError("Points must each contain exactly three coordinates")
    return math.sqrt(sum((float(a[i]) - float(b[i])) ** 2 for i in range(3)))


def point_aabb_distance(point: Point, box_min: Point, box_max: Point) -> float:
    """Minimum Euclidean distance from a point to an axis-aligned 3D box."""
    if not (len(point) == len(box_min) == len(box_max) == 3):
        raise ValueError("Point and box corners must be 3D")
    deltas = []
    for value, low, high in zip(point, box_min, box_max):
        if low > high:
            raise ValueError("Each box minimum must be <= its maximum")
        deltas.append(max(float(low) - float(value), 0.0, float(value) - float(high)))
    return math.sqrt(sum(delta * delta for delta in deltas))


def interpolate(a: Point, b: Point, t: float) -> tuple[float, float, float]:
    """Point at parameter t on segment a->b, where t is in [0, 1]."""
    return tuple(float(a[i]) + t * (float(b[i]) - float(a[i])) for i in range(3))


def segment_aabb_distance(
    start: Point,
    end: Point,
    box_min: Point,
    box_max: Point,
    *,
    iterations: int = 100,
) -> float:
    """Compute minimum distance between a segment and an axis-aligned box.

    Squared point-to-AABB distance along a segment is a convex, piecewise
    quadratic function of t. Golden-section minimization therefore finds its
    global minimum; endpoints are also checked explicitly. This avoids relying
    on sparse route sampling, which can miss a close pass or collision.
    """
    if not (len(start) == len(end) == len(box_min) == len(box_max) == 3):
        raise ValueError("Segment and box coordinates must be 3D")
    # Validate box bounds even when the segment is degenerate.
    for low, high in zip(box_min, box_max):
        if low > high:
            raise ValueError("Each box minimum must be <= its maximum")

    def distance_at(t: float) -> float:
        return point_aabb_distance(interpolate(start, end, t), box_min, box_max)

    left, right = 0.0, 1.0
    ratio = (math.sqrt(5.0) - 1.0) / 2.0
    x1 = right - ratio * (right - left)
    x2 = left + ratio * (right - left)
    f1, f2 = distance_at(x1), distance_at(x2)
    for _ in range(iterations):
        if f1 <= f2:
            right, x2, f2 = x2, x1, f1
            x1 = right - ratio * (right - left)
            f1 = distance_at(x1)
        else:
            left, x1, f1 = x1, x2, f2
            x2 = left + ratio * (right - left)
            f2 = distance_at(x2)
    return min(distance_at(0.0), distance_at(1.0), f1, f2)


def polyline_length(waypoints: Iterable[Point]) -> float:
    """Sum lengths of all consecutive straight segments in a route."""
    points = list(waypoints)
    if len(points) < 2:
        raise ValueError("A route must contain at least two waypoints")
    return sum(euclidean_distance(a, b) for a, b in zip(points, points[1:]))


def route_min_clearance(waypoints: Iterable[Point], obstacles: Iterable[dict]) -> float:
    """Minimum segment-to-obstacle distance over a complete polyline."""
    points = list(waypoints)
    boxes = list(obstacles)
    if len(points) < 2:
        raise ValueError("A route must contain at least two waypoints")
    if not boxes:
        return math.inf
    distances = [
        segment_aabb_distance(a, b, obstacle["min"], obstacle["max"])
        for a, b in zip(points, points[1:])
        for obstacle in boxes
    ]
    return min(distances)


def point_inside_bounds(point: Point, bounds_min: Point, bounds_max: Point, tol: float = 1e-9) -> bool:
    """Whether a point lies inside inclusive axis-aligned environment bounds."""
    return all(float(lo) - tol <= float(v) <= float(hi) + tol
               for v, lo, hi in zip(point, bounds_min, bounds_max))


def segment_inside_bounds(start: Point, end: Point, bounds_min: Point, bounds_max: Point, tol: float = 1e-9) -> bool:
    """A segment is inside a convex box iff both endpoints are inside it."""
    return (point_inside_bounds(start, bounds_min, bounds_max, tol)
            and point_inside_bounds(end, bounds_min, bounds_max, tol))
