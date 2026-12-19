
from __future__ import annotations

import math
from typing import Any

from tools.geometry import (
    polyline_length,
    route_min_clearance,
    point_inside_bounds,
    segment_inside_bounds,
)

TOLERANCE = 1e-6
MAX_WAYPOINTS = 30


def validate_route(
    route: list[list[float]],
    scene: dict[str, Any],
) -> dict[str, Any]:

    errors = []

    # 1. Validate basic route structure
    if not isinstance(route, list):
        return {
            "valid": False,
            "errors": ["Route must be a list."],
            "length_m": 0.0,
            "min_clearance_m": None,
        }

    if len(route) < 2:
        errors.append("Route must contain at least two waypoints.")

    if len(route) > MAX_WAYPOINTS:
        errors.append("Route exceeds 30 waypoints.")

    if errors:
        return {
            "valid": False,
            "errors": errors,
            "length_m": 0.0,
            "min_clearance_m": None,
        }

    # 2. Validate waypoint coordinates
    points = []

    try:
        for waypoint in route:

            if not isinstance(waypoint, (list, tuple)):
                raise ValueError()

            if len(waypoint) != 3:
                raise ValueError()

            if any(
                isinstance(value, bool)
                for value in waypoint
            ):
                raise ValueError()

            point = [float(value) for value in waypoint]

            if not all(math.isfinite(value) for value in point):
                raise ValueError()

            points.append(point)

    except (TypeError, ValueError, OverflowError):
        return {
            "valid": False,
            "errors": [
                "Every waypoint must contain three finite numeric coordinates."
            ],
            "length_m": 0.0,
            "min_clearance_m": None,
        }

    # 3. Validate scene information
    try:
        bounds = scene["bounds"]
        start = scene["start"]
        goal = scene["goal"]
        max_altitude = float(scene["max_altitude"])
        max_distance = float(scene["max_distance"])
        required_clearance = float(scene["clearance"])
        obstacles = scene["obstacles"]

        if not all(
            math.isfinite(value)
            for value in (
                max_altitude,
                max_distance,
                required_clearance,
                *start,
                *goal,
                *bounds["min"],
                *bounds["max"],
            )
        ):
            raise ValueError()

        if not isinstance(obstacles, list):
            raise ValueError()

        if (
            max_distance < 0
            or required_clearance < 0
        ):
            raise ValueError()

    except (KeyError, TypeError, ValueError, OverflowError):
        return {
            "valid": False,
            "errors": ["Scene contains missing or invalid constraints."],
            "length_m": 0.0,
            "min_clearance_m": None,
        }

    # 4. Check start and goal
    if any(
        abs(points[0][i] - start[i]) > TOLERANCE
        for i in range(3)
    ):
        errors.append("First waypoint does not match start.")

    if any(
        abs(points[-1][i] - goal[i]) > TOLERANCE
        for i in range(3)
    ):
        errors.append("Last waypoint does not match goal.")

    # 5. Check every waypoint
    for index, point in enumerate(points):

        if not point_inside_bounds(
            point,
            bounds["min"],
            bounds["max"],
            TOLERANCE,
        ):
            errors.append(
                f"Waypoint {index} is outside environment bounds."
            )

        if point[2] > max_altitude + TOLERANCE:
            errors.append(
                f"Waypoint {index} exceeds maximum altitude."
            )

    # 6. Check every complete segment
    for index in range(len(points) - 1):

        p1 = points[index]
        p2 = points[index + 1]

        if not segment_inside_bounds(
            p1,
            p2,
            bounds["min"],
            bounds["max"],
            TOLERANCE,
        ):
            errors.append(
                f"Segment {index} is outside environment bounds."
            )

    # 7. Calculate route length
    try:
        length = polyline_length(points)

    except (ValueError, TypeError, OverflowError):
        return {
            "valid": False,
            "errors": errors + ["Could not calculate route length."],
            "length_m": 0.0,
            "min_clearance_m": None,
        }

    if not math.isfinite(length):
        return {
            "valid": False,
            "errors": errors + ["Route length is not finite."],
            "length_m": 0.0,
            "min_clearance_m": None,
        }

    if length > max_distance + TOLERANCE:
        errors.append("Route exceeds maximum travel distance.")

    # 8. Calculate continuous obstacle clearance
    try:
        min_clearance = route_min_clearance(
            points,
            obstacles,
        )

    except (KeyError, ValueError, TypeError, OverflowError):
        return {
            "valid": False,
            "errors": errors + ["Could not calculate obstacle clearance."],
            "length_m": round(length, 3),
            "min_clearance_m": None,
        }

    if (
        not math.isfinite(min_clearance)
        and min_clearance != math.inf
    ):
        errors.append("Obstacle clearance is not a valid number.")

    elif min_clearance < required_clearance - TOLERANCE:
        errors.append("Minimum obstacle clearance violated.")

    # 9. Return independent validation result
    return {
        "valid": len(errors) == 0,
        "errors": errors,
        "length_m": round(length, 3),
        "min_clearance_m": (
            round(min_clearance, 3)
            if math.isfinite(min_clearance)
            else None
        ),
    }
