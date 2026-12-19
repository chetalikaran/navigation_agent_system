
from __future__ import annotations

import json
import math
import re
from typing import Any


class InstructionParseError(Exception):
    """Raised when a navigation instruction cannot be parsed."""


EXPECTED_FIELDS = {
    "scene_id",
    "preference",
    "requested_routes",
    "max_altitude",
    "max_distance",
    "clearance",
    "start",
    "goal",
}


def _extract_number(pattern: str, request: str) -> float | None:
    match = re.search(pattern, request, re.IGNORECASE)
    if not match:
        return None

    value = float(match.group(1))
    if not math.isfinite(value) or value < 0:
        raise InstructionParseError("Invalid numeric constraint.")

    return value


def _extract_coordinate(
    pattern: str,
    request: str,
) -> list[float] | None:
    match = re.search(pattern, request, re.IGNORECASE)
    if not match:
        return None

    try:
        values = json.loads(match.group(1))
    except json.JSONDecodeError as exc:
        raise InstructionParseError(
            "Coordinates must be valid JSON arrays."
        ) from exc

    if (
        not isinstance(values, list)
        or len(values) != 3
        or any(
            isinstance(v, bool)
            or not isinstance(v, (int, float))
            or not math.isfinite(v)
            for v in values
        )
    ):
        raise InstructionParseError(
            "Coordinates must contain exactly three finite numbers."
        )

    return [float(v) for v in values]


def parse_instruction(request: str) -> dict[str, Any]:
    if not isinstance(request, str) or not request.strip():
        raise InstructionParseError("Instruction cannot be empty.")

    text = request.strip()

    result = {
        "scene_id": None,
        "preference": None,
        "requested_routes": None,
        "max_altitude": None,
        "max_distance": None,
        "clearance": None,
        "start": None,
        "goal": None,
    }

    # Route preference
    if re.search(r"\b(shortest|shortest route)\b", text, re.I):
        result["preference"] = "shortest"
    elif re.search(
        r"\b(maximum|maximize|maximise|highest|greatest)\s+clearance\b"
        r"|\bclearance\s+(?:maximisation|maximization)\b",
        text,
        re.I,
    ):
        result["preference"] = "clearance"

    # Number of requested routes
    route_match = re.search(
        r"\b(\d+)\s+(?:alternative\s+)?routes?\b",
        text,
        re.I,
    )
    if route_match:
        count = int(route_match.group(1))
        if not 1 <= count <= 3:
            raise InstructionParseError(
                "Requested routes must be between 1 and 3."
            )
        result["requested_routes"] = count

    # Numerical constraints
    result["max_altitude"] = _extract_number(
        r"\b(?:"
        r"max(?:imum)?\s+altitude"
        r"|altitude\s+limit"
        r"|limit\s+altitude"
        r")\s*(?:of|is|to|at|:|=)?\s*"
        r"(\d+(?:\.\d+)?)\s*(?:m|metres?|meters?)\b",
        text,
    )

    result["max_distance"] = _extract_number(
        r"\b(?:"
        r"max(?:imum)?\s+distance"
        r"|distance\s+limit"
        r"|limit\s+distance"
        r")\s*(?:of|is|to|at|:|=)?\s*"
        r"(\d+(?:\.\d+)?)\s*(?:m|metres?|meters?)\b",
        text,
    )

    result["clearance"] = _extract_number(
        r"\b(?:"
        r"clearance"
        r"|obstacle\s+clearance"
        r"|minimum\s+clearance"
        r")\s*(?:of|is|to|at|:|=)?\s*"
        r"(\d+(?:\.\d+)?)\s*(?:m|metres?|meters?)\b",
        text,
    )

    # Explicit 3D coordinates
    result["start"] = _extract_coordinate(
        r"\bstart(?:\s+position)?\s*(?:at|is|:|=)\s*(\[[^\]]+\])",
        text,
    )

    result["goal"] = _extract_coordinate(
        r"\bgoal(?:\s+position)?\s*(?:at|is|:|=)\s*(\[[^\]]+\])",
        text,
    )

    # Scene identifier: "scene: B", "scene id B", or "case B"
    scene_match = re.search(
        r"\b(?:"
        r"scene\s*(?:id)?\s*[:=]?\s*"
        r"|case\s+"
        r")([A-Za-z0-9_-]+)\b",
        text,
        re.I,
    )
    if scene_match:
        result["scene_id"] = scene_match.group(1)

    return result


class InstructionParser:
    """Deterministic parser for navigation instructions."""

    def __init__(self, llm_client: Any = None):
        self.llm_client = llm_client

    def parse(self, request: str) -> dict[str, Any]:
        return parse_instruction(request)
