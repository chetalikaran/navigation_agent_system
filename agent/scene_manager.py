
from __future__ import annotations

import copy
import json
import math
from pathlib import Path
from typing import Any


class SceneError(Exception):
    """Raised when a scene or session is invalid."""


class SceneManager:
    """
    Loads, validates, and manages navigation scenes.

    Supports:
    - Loading scenes from JSON files.
    - Switching between validated scenes.
    - Updating explicitly requested constraints.
    - Saving and restoring session state.
    """

    REQUIRED_FIELDS = {
        "id",
        "bounds",
        "start",
        "goal",
        "max_altitude",
        "max_distance",
        "clearance",
        "obstacles",
        "preference",
    }

    def __init__(self, scene: dict[str, Any] | None = None):
        self.scene: dict[str, Any] | None = None

        if scene is not None:
            self.set_scene(scene)

    @staticmethod
    def _validate_number(
        value: Any,
        field: str,
        minimum: float = 0.0,
    ) -> None:
        if isinstance(value, bool) or not isinstance(value, (int, float)):
            raise SceneError(f"{field} must be a number.")

        if not math.isfinite(value):
            raise SceneError(f"{field} must be finite.")

        if value < minimum:
            raise SceneError(f"{field} must be at least {minimum}.")

    @staticmethod
    def _validate_point(point: Any, field: str) -> None:
        if not isinstance(point, list) or len(point) != 3:
            raise SceneError(
                f"{field} must contain exactly 3 coordinates."
            )

        for index, coordinate in enumerate(point):
            SceneManager._validate_number(
                coordinate,
                f"{field}[{index}]",
            )

    @classmethod
    def validate_scene(cls, scene: dict[str, Any]) -> None:
        """Validate the complete scene structure and its constraints."""

        if not isinstance(scene, dict):
            raise SceneError("Scene must be a JSON object.")

        missing = cls.REQUIRED_FIELDS - set(scene.keys())

        if missing:
            raise SceneError(
                f"Scene is missing required fields: {sorted(missing)}"
            )

        if not isinstance(scene["id"], str) or not scene["id"].strip():
            raise SceneError("Scene id must be a non-empty string.")

        bounds = scene["bounds"]

        if not isinstance(bounds, dict):
            raise SceneError("bounds must be an object.")

        if "min" not in bounds or "max" not in bounds:
            raise SceneError("bounds must contain min and max.")

        cls._validate_point(bounds["min"], "bounds.min")
        cls._validate_point(bounds["max"], "bounds.max")

        for axis in range(3):
            if bounds["min"][axis] >= bounds["max"][axis]:
                raise SceneError(
                    f"Invalid bounds on axis {axis}: "
                    "min must be less than max."
                )

        cls._validate_point(scene["start"], "start")
        cls._validate_point(scene["goal"], "goal")

        cls._validate_number(
            scene["max_altitude"],
            "max_altitude",
        )

        cls._validate_number(
            scene["max_distance"],
            "max_distance",
            minimum=0.0,
        )

        if scene["max_distance"] <= 0:
            raise SceneError(
                "max_distance must be greater than zero."
            )

        cls._validate_number(
            scene["clearance"],
            "clearance",
        )

        if scene["preference"] not in {"shortest", "clearance"}:
            raise SceneError(
                "preference must be 'shortest' or 'clearance'."
            )

        obstacles = scene["obstacles"]

        if not isinstance(obstacles, list):
            raise SceneError("obstacles must be a list.")

        obstacle_ids = set()

        for index, obstacle in enumerate(obstacles):
            if not isinstance(obstacle, dict):
                raise SceneError(
                    f"Obstacle {index} must be an object."
                )

            for field in ("id", "min", "max"):
                if field not in obstacle:
                    raise SceneError(
                        f"Obstacle {index} is missing '{field}'."
                    )

            obstacle_id = obstacle["id"]

            if (
                not isinstance(obstacle_id, str)
                or not obstacle_id.strip()
            ):
                raise SceneError(
                    f"Obstacle {index} must have a non-empty string id."
                )

            if obstacle_id in obstacle_ids:
                raise SceneError(
                    f"Duplicate obstacle id: {obstacle_id}"
                )

            obstacle_ids.add(obstacle_id)

            cls._validate_point(
                obstacle["min"],
                f"obstacles[{index}].min",
            )

            cls._validate_point(
                obstacle["max"],
                f"obstacles[{index}].max",
            )

            for axis in range(3):
                if obstacle["min"][axis] > obstacle["max"][axis]:
                    raise SceneError(
                        f"Obstacle {obstacle_id} has invalid bounds."
                    )

    def set_scene(self, scene: dict[str, Any]) -> None:
        """Validate and activate a scene."""

        candidate = copy.deepcopy(scene)
        self.validate_scene(candidate)
        self.scene = candidate

    def switch_scene(self, scene: dict[str, Any]) -> dict[str, Any]:
        """
        Switch to another trusted scene dataset.

        The supplied scene must come from a known dataset, not from
        LLM-generated obstacle or environment coordinates.
        """

        self.set_scene(scene)
        return self.get_scene()

    def load_scene(self, scene_path: str | Path) -> dict[str, Any]:
        """Load and activate a scene from a JSON file."""

        path = Path(scene_path)

        if not path.is_file():
            raise SceneError(f"Scene file not found: {path}")

        try:
            with path.open("r", encoding="utf-8") as file:
                scene = json.load(file)

        except json.JSONDecodeError as exc:
            raise SceneError(
                f"Invalid JSON in scene file: {exc}"
            ) from exc

        self.set_scene(scene)
        return self.get_scene()

    def get_scene(self) -> dict[str, Any]:
        """Return a safe copy of the active scene."""

        if self.scene is None:
            raise SceneError("No scene has been loaded.")

        return copy.deepcopy(self.scene)

    def update_from_instruction(
        self,
        parsed_instruction: dict[str, Any],
    ) -> dict[str, Any]:
        """
        Apply only explicitly requested constraint changes.

        Unspecified constraints remain unchanged.

        Scene switching must happen separately through switch_scene()
        using a trusted scene dataset.
        """

        if self.scene is None:
            raise SceneError(
                "Load a scene before applying instructions."
            )

        if not isinstance(parsed_instruction, dict):
            raise SceneError(
                "Parsed instruction must be an object."
            )

        allowed_fields = {
            "scene_id",
            "preference",
            "requested_routes",
            "max_altitude",
            "max_distance",
            "clearance",
            "start",
            "goal",
        }

        unknown = set(parsed_instruction) - allowed_fields

        if unknown:
            raise SceneError(
                f"Unknown instruction fields: {sorted(unknown)}"
            )

        candidate = self.get_scene()

        requested_scene_id = parsed_instruction.get("scene_id")

        if requested_scene_id is not None:
            if (
                not isinstance(requested_scene_id, str)
                or not requested_scene_id.strip()
            ):
                raise SceneError(
                    "scene_id must be a non-empty string."
                )

            if requested_scene_id != candidate["id"]:
                raise SceneError(
                    f"Instruction refers to scene {requested_scene_id}, "
                    f"but active scene is {candidate['id']}. "
                    "Switch to the requested trusted dataset first."
                )

        field_mapping = {
            "preference": "preference",
            "max_altitude": "max_altitude",
            "max_distance": "max_distance",
            "clearance": "clearance",
            "start": "start",
            "goal": "goal",
        }

        for instruction_field, scene_field in field_mapping.items():
            value = parsed_instruction.get(instruction_field)

            if value is not None:
                candidate[scene_field] = copy.deepcopy(value)

        self.set_scene(candidate)

        return self.get_scene()

    def save_session(self, session_path: str | Path) -> None:
        """Persist the active scene as session JSON."""

        scene = self.get_scene()
        path = Path(session_path)

        path.parent.mkdir(parents=True, exist_ok=True)

        temporary_path = path.with_suffix(
            path.suffix + ".tmp"
        )

        with temporary_path.open("w", encoding="utf-8") as file:
            json.dump(scene, file, indent=2)

        temporary_path.replace(path)

    def load_session(self, session_path: str | Path) -> dict[str, Any]:
        """Restore a previously saved scene session."""

        return self.load_scene(session_path)
