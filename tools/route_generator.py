
from __future__ import annotations

import heapq
import itertools
import math
from typing import Any

from tools.geometry import (
    euclidean_distance,
    point_aabb_distance,
    segment_aabb_distance,
    segment_inside_bounds,
)
from tools.route_validator import validate_route


TOLERANCE = 1e-6
GRID_STEP = 0.5
MAX_WAYPOINTS = 30
MAX_EXPANSIONS = 150000
MAX_ROUTES = 3
MAX_SEARCH_ATTEMPTS = 36

DISTINCT_DISTANCE = 1.5
SAMPLE_STEP = 0.02
PREFERRED_SEPARATION = 2.0
BASE_PENALTY = 12.0


def _point_is_safe(
    point: list[float],
    scene: dict[str, Any],
) -> bool:
    """Check whether a point satisfies all spatial constraints."""
    bounds = scene["bounds"]

    for axis in range(3):
        if not (
            bounds["min"][axis] - TOLERANCE
            <= point[axis]
            <= bounds["max"][axis] + TOLERANCE
        ):
            return False

    if point[2] > scene["max_altitude"] + TOLERANCE:
        return False

    for obstacle in scene["obstacles"]:
        distance = point_aabb_distance(
            point,
            obstacle["min"],
            obstacle["max"],
        )

        if distance < scene["clearance"] - TOLERANCE:
            return False

    return True


def _edge_is_safe(
    start: list[float],
    end: list[float],
    scene: dict[str, Any],
) -> bool:
    """Validate the complete straight segment."""
    bounds = scene["bounds"]

    if not segment_inside_bounds(
        start,
        end,
        bounds["min"],
        bounds["max"],
        TOLERANCE,
    ):
        return False

    if (
        start[2] > scene["max_altitude"] + TOLERANCE
        or end[2] > scene["max_altitude"] + TOLERANCE
    ):
        return False

    for obstacle in scene["obstacles"]:
        distance = segment_aabb_distance(
            start,
            end,
            obstacle["min"],
            obstacle["max"],
        )

        if distance < scene["clearance"] - TOLERANCE:
            return False

    return True


def _build_grid(
    scene: dict[str, Any],
) -> tuple[
    dict[tuple[int, int, int], list[float]],
    dict[tuple[int, int, int], list[tuple[int, int, int]]],
    tuple[int, int, int],
    tuple[int, int, int],
]:
    """Build a 3D grid containing safe points and safe connections."""
    bounds = scene["bounds"]
    lower = bounds["min"]
    upper = bounds["max"]

    start = [float(value) for value in scene["start"]]
    goal = [float(value) for value in scene["goal"]]

    def to_key(
        point: list[float],
    ) -> tuple[int, int, int]:
        return tuple(
            round(
                (point[axis] - float(lower[axis])) / GRID_STEP
            )
            for axis in range(3)
        )

    def to_point(
        key: tuple[int, int, int],
    ) -> list[float]:
        return [
            float(lower[axis]) + key[axis] * GRID_STEP
            for axis in range(3)
        ]

    max_indices = tuple(
        math.floor(
            (float(upper[axis]) - float(lower[axis]))
            / GRID_STEP
            + TOLERANCE
        )
        for axis in range(3)
    )

    points: dict[
        tuple[int, int, int],
        list[float],
    ] = {}

    for i in range(max_indices[0] + 1):
        for j in range(max_indices[1] + 1):
            for k in range(max_indices[2] + 1):
                key = (i, j, k)
                point = to_point(key)

                if _point_is_safe(point, scene):
                    points[key] = point

    start_key = to_key(start)
    goal_key = to_key(goal)

    for key, point in (
        (start_key, start),
        (goal_key, goal),
    ):
        grid_point = to_point(key)

        if euclidean_distance(point, grid_point) > TOLERANCE:
            raise ValueError(
                "Start and goal must align with the planner grid. "
                "Adjust GRID_STEP or the scene coordinates."
            )

        if not _point_is_safe(point, scene):
            raise ValueError(
                "The scene start or goal is not a safe position."
            )

        points[key] = point

    adjacency = {
        key: [] for key in points
    }

    directions = [
        (dx, dy, dz)
        for dx, dy, dz in itertools.product(
            (-1, 0, 1),
            repeat=3,
        )
        if (dx, dy, dz) != (0, 0, 0)
    ]

    for key, point in points.items():
        for dx, dy, dz in directions:
            neighbour_key = (
                key[0] + dx,
                key[1] + dy,
                key[2] + dz,
            )

            if neighbour_key not in points:
                continue

            neighbour = points[neighbour_key]

            if _edge_is_safe(point, neighbour, scene):
                adjacency[key].append(neighbour_key)

    return points, adjacency, start_key, goal_key


def _sample_polyline(
    route: list[list[float]],
    step: float = SAMPLE_STEP,
) -> list[list[float]]:
    """Sample every route segment at intervals no greater than step."""
    samples = [route[0]]

    for start, end in zip(route, route[1:]):
        length = euclidean_distance(start, end)

        if length == 0:
            continue

        divisions = max(1, math.ceil(length / step))

        for index in range(1, divisions + 1):
            t = index / divisions

            samples.append([
                start[axis]
                + t * (end[axis] - start[axis])
                for axis in range(3)
            ])

    return samples


def _minimum_sample_distance(
    point: list[float],
    samples: list[list[float]],
) -> float:
    """Find the distance to the nearest point in sampled routes."""
    return min(
        euclidean_distance(point, sample)
        for sample in samples
    )


def _has_distinct_points(
    first_samples: list[list[float]],
    second_samples: list[list[float]],
) -> bool:
    """Check whether at least one point is sufficiently separated."""
    threshold_squared = DISTINCT_DISTANCE ** 2

    for point in first_samples:
        sufficiently_far = True

        for other in second_samples:
            distance_squared = sum(
                (point[axis] - other[axis]) ** 2
                for axis in range(3)
            )

            if distance_squared < threshold_squared:
                sufficiently_far = False
                break

        if sufficiently_far:
            return True

    return False


def routes_are_distinct(
    first: list[list[float]],
    second: list[list[float]],
) -> bool:
    """Apply the assessment's two-direction distinctness rule."""
    first_samples = _sample_polyline(first)
    second_samples = _sample_polyline(second)

    return (
        _has_distinct_points(first_samples, second_samples)
        and _has_distinct_points(second_samples, first_samples)
    )


def _simplify_route(
    route: list[list[float]],
    scene: dict[str, Any],
) -> list[list[float]]:
    """Remove unnecessary waypoints without making unsafe segments."""
    if len(route) <= 2:
        return route

    simplified = [route[0]]
    current = 0

    while current < len(route) - 1:
        next_index = len(route) - 1

        while next_index > current + 1:
            if _edge_is_safe(
                route[current],
                route[next_index],
                scene,
            ):
                break

            next_index -= 1

        simplified.append(route[next_index])
        current = next_index

    return simplified


def _alternative_penalty(
    start: list[float],
    end: list[float],
    previous_samples: list[list[float]],
    penalty_scale: float,
) -> float:
    """Penalize edges that follow previously explored routes."""
    if not previous_samples:
        return 0.0

    midpoint = [
        (start[axis] + end[axis]) / 2.0
        for axis in range(3)
    ]

    nearest = _minimum_sample_distance(
        midpoint,
        previous_samples,
    )

    if nearest >= PREFERRED_SEPARATION:
        return 0.0

    difference = PREFERRED_SEPARATION - nearest

    return (
        BASE_PENALTY
        * penalty_scale
        * difference ** 2
    )


def _find_path(
    points: dict[tuple[int, int, int], list[float]],
    adjacency: dict[
        tuple[int, int, int],
        list[tuple[int, int, int]],
    ],
    start_key: tuple[int, int, int],
    goal_key: tuple[int, int, int],
    previous_samples: list[list[float]],
    penalty_scale: float,
) -> list[list[float]] | None:
    """Find a path using A* with route-diversity penalties."""
    start_point = points[start_key]
    goal_point = points[goal_key]

    queue = [
        (
            euclidean_distance(start_point, goal_point),
            0.0,
            start_key,
        )
    ]

    costs = {start_key: 0.0}

    parents: dict[
        tuple[int, int, int],
        tuple[int, int, int] | None,
    ] = {
        start_key: None
    }

    expansions = 0

    while queue:
        _, current_cost, current = heapq.heappop(queue)

        if current_cost > costs.get(
            current,
            math.inf,
        ) + TOLERANCE:
            continue

        if current == goal_key:
            path = []
            key = current

            while key is not None:
                path.append(points[key])
                key = parents[key]

            path.reverse()
            return path

        expansions += 1

        if expansions > MAX_EXPANSIONS:
            return None

        current_point = points[current]

        for neighbour_key in adjacency[current]:
            neighbour_point = points[neighbour_key]

            edge_length = euclidean_distance(
                current_point,
                neighbour_point,
            )

            penalty = _alternative_penalty(
                current_point,
                neighbour_point,
                previous_samples,
                penalty_scale,
            )

            new_cost = current_cost + edge_length + penalty

            if new_cost + TOLERANCE < costs.get(
                neighbour_key,
                math.inf,
            ):
                costs[neighbour_key] = new_cost
                parents[neighbour_key] = current

                heuristic = euclidean_distance(
                    neighbour_point,
                    goal_point,
                )

                heapq.heappush(
                    queue,
                    (
                        new_cost + heuristic,
                        new_cost,
                        neighbour_key,
                    ),
                )

    return None


def generate_routes(
    scene: dict[str, Any],
    max_routes: int = 3,
) -> list[list[list[float]]]:
    """
    Generate up to three distinct and independently validated routes.

    The planner uses a 0.5 m grid and A* search. Repeated searches
    progressively penalize previously explored route corridors.

    Returning fewer than max_routes does not prove infeasibility.
    """
    if (
        not isinstance(max_routes, int)
        or isinstance(max_routes, bool)
        or not 1 <= max_routes <= MAX_ROUTES
    ):
        raise ValueError(
            "max_routes must be an integer between 1 and 3."
        )

    points, adjacency, start_key, goal_key = _build_grid(scene)

    accepted_routes: list[list[list[float]]] = []
    accepted_samples: list[list[list[float]]] = []

    # Include rejected candidates in the search-avoidance set.
    # This helps subsequent searches explore other corridors.
    explored_samples: list[list[float]] = []

    for attempt in range(MAX_SEARCH_ATTEMPTS):
        if len(accepted_routes) >= max_routes:
            break

        # Increase the avoidance strength every four attempts.
        penalty_scale = 2 ** min(attempt // 4, 5)

        path = _find_path(
            points,
            adjacency,
            start_key,
            goal_key,
            explored_samples,
            penalty_scale,
        )

        if path is None:
            break

        route = _simplify_route(path, scene)
        samples = _sample_polyline(route)

        # Remember this candidate so the next search can explore
        # a different corridor, even if this candidate is rejected.
        explored_samples.extend(samples)

        if len(route) > MAX_WAYPOINTS:
            continue

        validation = validate_route(route, scene)

        if not validation["valid"]:
            continue

        is_distinct_from_all = all(
            (
                _has_distinct_points(samples, previous)
                and _has_distinct_points(previous, samples)
            )
            for previous in accepted_samples
        )

        if not is_distinct_from_all:
            continue

        accepted_routes.append(route)
        accepted_samples.append(samples)

    return accepted_routes
