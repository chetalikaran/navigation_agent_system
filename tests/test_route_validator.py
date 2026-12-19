
import pytest

from tools.route_validator import validate_route


@pytest.fixture
def scene():
    return {
        "bounds": {
            "min": [0, 0, 0],
            "max": [10, 10, 10],
        },
        "start": [1, 5, 2],
        "goal": [9, 5, 2],
        "max_altitude": 9,
        "max_distance": 30,
        "clearance": 0.5,
        "obstacles": [
            {
                "id": "O1",
                "min": [4, 3, 0],
                "max": [6, 7, 5],
            }
        ],
    }


def test_valid_route(scene):
    route = [
        [1, 5, 2],
        [3, 2, 2],
        [7, 2, 2],
        [9, 5, 2],
    ]

    result = validate_route(route, scene)

    assert result["valid"] is True
    assert result["errors"] == []


def test_route_through_obstacle_is_rejected(scene):
    route = [
        [1, 5, 2],
        [9, 5, 2],
    ]

    result = validate_route(route, scene)

    assert result["valid"] is False
    assert any("clearance" in error.lower() for error in result["errors"])


def test_route_exceeding_altitude_is_rejected(scene):
    route = [
        [1, 5, 2],
        [5, 8, 10],
        [9, 5, 2],
    ]

    result = validate_route(route, scene)

    assert result["valid"] is False
    assert any("altitude" in error.lower() for error in result["errors"])


def test_route_exceeding_max_distance_is_rejected(scene):
    scene["max_distance"] = 5

    route = [
        [1, 5, 2],
        [3, 2, 2],
        [7, 2, 2],
        [9, 5, 2],
    ]

    result = validate_route(route, scene)

    assert result["valid"] is False
    assert any("distance" in error.lower() for error in result["errors"])


def test_route_with_wrong_start_is_rejected(scene):
    route = [
        [2, 5, 2],
        [9, 5, 2],
    ]

    result = validate_route(route, scene)

    assert result["valid"] is False
    assert any("start" in error.lower() for error in result["errors"])


def test_route_with_too_many_waypoints_is_rejected(scene):
    route = [[1, 5, 2]] + [
        [2 + i * 0.1, 2, 2] for i in range(30)
    ]

    result = validate_route(route, scene)

    assert result["valid"] is False
    assert any("30 waypoints" in error.lower() for error in result["errors"])


def test_nan_coordinate_is_rejected(scene):
    route = [
        [1, 5, 2],
        [float("nan"), 2, 2],
        [9, 5, 2],
    ]

    result = validate_route(route, scene)

    assert result["valid"] is False
    assert any("finite numeric" in error.lower() for error in result["errors"])
