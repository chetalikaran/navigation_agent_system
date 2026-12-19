
from __future__ import annotations

import copy
import json
import math
from functools import cmp_to_key
from pathlib import Path
from typing import Any

from agent.event_logger import EventLogger

from agent.instruction_parser import InstructionParser
from agent.scene_manager import SceneManager, SceneError
from agent.tool_selector import ToolSelector, ToolSelectionError
from tools.tool_registry import ToolRegistry, ToolRegistryError
from tools.route_generator import routes_are_distinct


class OrchestratorError(Exception):
    """Raised when the navigation workflow cannot continue."""


class NavigationOrchestrator:
    """
    Coordinates the complete navigation-agent workflow.

    Workflow:
        1. Load a scene or restore a session.
        2. Parse the natural-language instruction.
        3. Switch to a trusted dataset if requested.
        4. Apply explicitly requested constraints.
        5. Ask the LLM to select the route-generation tool.
        6. Generate candidate routes using deterministic Python.
        7. Validate every candidate.
        8. Reject invalid and duplicate routes.
        9. Rank valid routes.
        10. Return a result matching the assessment schema.
    """

    MAX_ATTEMPTS = 12
    MAX_TOOL_RETRIES = 3
    MAX_ROUTES = 3

    def __init__(
        self,
        scene_manager: SceneManager | None = None,
        parser: InstructionParser | None = None,
        tool_selector: ToolSelector | None = None,
        registry: ToolRegistry | None = None,
        dataset_dir: str | Path | None = None,
    ):
        self.project_root = Path(__file__).resolve().parents[1]
        self.logger = EventLogger(self.project_root / "logs" / "navigation.jsonl")

        self.dataset_dir = (
            Path(dataset_dir)
            if dataset_dir is not None
            else self.project_root / "datasets"
        )

        self.scene_manager = scene_manager or SceneManager()
        self.parser = parser or InstructionParser()

        self.registry = registry or ToolRegistry()

        self.tool_selector = tool_selector or ToolSelector(
            registry=self.registry
        )

        self.rejected_routes: list[dict[str, Any]] = []

    # ---------------------------------------------------------
    # Scene and session management
    # ---------------------------------------------------------

    def _load_initial_scene(
        self,
        scene_path: str | Path,
        session_path: str | Path | None,
    ) -> dict[str, Any]:

        if session_path is not None and Path(session_path).is_file():
            return self.scene_manager.load_session(session_path)

        return self.scene_manager.load_scene(scene_path)

    @staticmethod
    def _normalise_scene_id(scene_id: str) -> str:
        """
        Convert common scene references into A, B, or C.

        Examples:
            B       -> B
            case B  -> B
            case_b  -> B
        """

        value = scene_id.strip().upper()
        value = value.replace("CASE", "")
        value = value.replace("_", "")
        value = value.replace("-", "")
        value = value.strip()

        return value

    def _switch_to_requested_scene(
        self,
        requested_scene_id: str | None,
    ) -> dict[str, Any]:

        current_scene = self.scene_manager.get_scene()

        if requested_scene_id is None:
            return current_scene

        normalised_id = self._normalise_scene_id(requested_scene_id)

        if normalised_id == current_scene["id"].upper():
            return current_scene

        if normalised_id not in {"A", "B", "C"}:
            raise SceneError(
                f"Unknown requested scene: {requested_scene_id}. "
                "Available scenes are A, B, and C."
            )

        scene_path = self.dataset_dir / f"case_{normalised_id.lower()}.json"

        if not scene_path.is_file():
            raise SceneError(
                f"Trusted scene dataset not found: {scene_path}"
            )

        return self.scene_manager.load_scene(scene_path)

    # ---------------------------------------------------------
    # Constraint handling
    # ---------------------------------------------------------

    @staticmethod
    def _get_constraints(scene: dict[str, Any]) -> dict[str, Any]:

        return {
            "start": copy.deepcopy(scene["start"]),
            "goal": copy.deepcopy(scene["goal"]),
            "max_altitude": scene["max_altitude"],
            "max_distance": scene["max_distance"],
            "clearance": scene["clearance"],
            "obstacle_ids": [
                obstacle["id"]
                for obstacle in scene["obstacles"]
            ],
        }

    # ---------------------------------------------------------
    # Deterministic infeasibility checks
    # ---------------------------------------------------------

    @staticmethod
    def _distance_between(
        point_a: list[float],
        point_b: list[float],
    ) -> float:

        return math.sqrt(
            sum(
                (point_a[index] - point_b[index]) ** 2
                for index in range(3)
            )
        )

    @classmethod
    def _prove_infeasibility(
        cls,
        scene: dict[str, Any],
    ) -> dict[str, str] | None:
        """
        Check a few conditions that can prove no valid route exists.

        This is deliberately conservative. If the agent cannot prove
        infeasibility, it must continue planning instead of guessing.
        """

        start = scene["start"]
        goal = scene["goal"]
        bounds = scene["bounds"]

        # A route cannot be shorter than the straight-line distance.
        direct_distance = cls._distance_between(start, goal)

        if direct_distance > scene["max_distance"] + 1e-6:
            return {
                "kind": "proven",
                "code": "DISTANCE_LIMIT",
                "reason": (
                    f"The straight-line distance between start and goal "
                    f"is {direct_distance:.3f} m, which exceeds the "
                    f"maximum allowed distance of "
                    f"{scene['max_distance']:.3f} m. No route can satisfy "
                    f"the distance constraint."
                ),
            }

        # Detect an axis-aligned obstacle wall that spans the entire
        # environment in the other two dimensions.
        for obstacle in scene["obstacles"]:

            obstacle_min = obstacle["min"]
            obstacle_max = obstacle["max"]

            for axis in range(3):

                other_axes = [
                    other_axis
                    for other_axis in range(3)
                    if other_axis != axis
                ]

                spans_environment = all(
                    obstacle_min[other_axis]
                    <= bounds["min"][other_axis] + 1e-6
                    and
                    obstacle_max[other_axis]
                    >= bounds["max"][other_axis] - 1e-6
                    for other_axis in other_axes
                )

                if not spans_environment:
                    continue

                start_coordinate = start[axis]
                goal_coordinate = goal[axis]

                low_coordinate = min(
                    start_coordinate,
                    goal_coordinate,
                )

                high_coordinate = max(
                    start_coordinate,
                    goal_coordinate,
                )

                separates_endpoints = (
                    start_coordinate < obstacle_min[axis]
                    and goal_coordinate > obstacle_max[axis]
                ) or (
                    goal_coordinate < obstacle_min[axis]
                    and start_coordinate > obstacle_max[axis]
                )

                obstacle_between_endpoints = (
                    obstacle_min[axis] >= low_coordinate
                    and obstacle_max[axis] <= high_coordinate
                )

                if (
                    separates_endpoints
                    and obstacle_between_endpoints
                ):
                    return {
                        "kind": "proven",
                        "code": "WALL_SEPARATES_START_GOAL",
                        "reason": (
                            f"Obstacle {obstacle['id']} spans the full "
                            f"environment in two dimensions and separates "
                            f"the start from the goal along axis "
                            f"{axis}. There is no collision-free path "
                            f"inside the scene boundaries."
                        ),
                    }

        return None

    # ---------------------------------------------------------
    # Candidate validation and rejection
    # ---------------------------------------------------------

    @staticmethod
    def _valid_waypoint_structure(route: Any) -> bool:

        if not isinstance(route, list):
            return False

        if not 2 <= len(route) <= 30:
            return False

        for point in route:

            if not isinstance(point, (list, tuple)):
                return False

            if len(point) != 3:
                return False

            for coordinate in point:

                if isinstance(coordinate, bool):
                    return False

                if not isinstance(coordinate, (int, float)):
                    return False

                if not math.isfinite(coordinate):
                    return False

        return True

    @staticmethod
    def _failed_checks(errors: list[str]) -> list[str]:

        checks = set()

        for error in errors:
            message = str(error).lower()

            if "clearance" in message or "obstacle" in message:
                checks.add("obstacle_clearance")

            if "bounds" in message or "inside" in message:
                checks.add("bounds")

            if "altitude" in message:
                checks.add("altitude")

            if "distance" in message or "length" in message:
                checks.add("distance")

        return sorted(checks)

    def _record_rejected_route(
        self,
        route: Any,
        validation: dict[str, Any],
    ) -> None:

        if not self._valid_waypoint_structure(route):
            return

        failed_checks = self._failed_checks(
            validation.get("errors", [])
        )

        # The schema only accepts these four failed-check categories.
        # Do not invent a failure category for an unclassified error.
        if not failed_checks:
            return

        self.rejected_routes.append(
            {
                "waypoints": copy.deepcopy(route),
                "failed_checks": failed_checks,
            }
        )
        self.logger.log("route_rejected", failed_checks=failed_checks)

    def _validate_candidate(
        self,
        route: Any,
        scene: dict[str, Any],
    ) -> dict[str, Any] | None:
        """
        Run deterministic validation.

        Returns validation metrics only when the candidate is valid.
        """

        self.logger.log("tool_call", tool="validate_route", scene_id=scene.get("id"))
        validation = self.registry.execute(
            "validate_route",
            {
                "route": route,
                "scene": scene,
            },
        )
        self.logger.log(
            "validation_outcome",
            scene_id=scene.get("id"),
            valid=bool(validation.get("valid", False)),
            length_m=validation.get("length_m"),
            min_clearance_m=validation.get("min_clearance_m"),
            errors=validation.get("errors", validation.get("failed_checks")),
        )

        if not validation.get("valid", False):
            self._record_rejected_route(route, validation)
            return None

        if not self._valid_waypoint_structure(route):
            self.logger.log(
                "validation_outcome",
                valid=False,
                reason="invalid_waypoint_structure",
            )
            return None

        return {
            "waypoints": copy.deepcopy(route),
            "length_m": float(validation["length_m"]),
            "min_clearance_m": float(
                validation["min_clearance_m"]
            ),
        }

    # ---------------------------------------------------------
    # Route ranking
    # ---------------------------------------------------------

    @staticmethod
    def _compare_routes(
        route_a: dict[str, Any],
        route_b: dict[str, Any],
        preference: str,
    ) -> int:
        """
        Compare routes using the assessment's 0.001 m tie tolerance.
        """

        tolerance = 0.001

        if preference == "shortest":
            primary_a = route_a["length_m"]
            primary_b = route_b["length_m"]

            secondary_a = route_a["min_clearance_m"]
            secondary_b = route_b["min_clearance_m"]

        else:
            primary_a = route_a["min_clearance_m"]
            primary_b = route_b["min_clearance_m"]

            secondary_a = route_a["length_m"]
            secondary_b = route_b["length_m"]

        primary_difference = primary_a - primary_b

        if abs(primary_difference) > tolerance:

            if preference == "shortest":
                return -1 if primary_difference < 0 else 1

            return -1 if primary_difference > 0 else 1

        secondary_difference = secondary_a - secondary_b

        if abs(secondary_difference) > tolerance:

            if preference == "shortest":
                return -1 if secondary_difference > 0 else 1

            return -1 if secondary_difference < 0 else 1

        # Fewer waypoints win the next tie-break.
        count_a = len(route_a["waypoints"])
        count_b = len(route_b["waypoints"])

        if count_a != count_b:
            return -1 if count_a < count_b else 1

        # Final tie-break: lexicographic waypoint ordering.
        points_a = tuple(
            coordinate
            for point in route_a["waypoints"]
            for coordinate in point
        )

        points_b = tuple(
            coordinate
            for point in route_b["waypoints"]
            for coordinate in point
        )

        if points_a < points_b:
            return -1

        if points_a > points_b:
            return 1

        return 0

    def _rank_routes(
        self,
        routes: list[dict[str, Any]],
        preference: str,
    ) -> list[dict[str, Any]]:

        ranked = sorted(
            routes,
            key=cmp_to_key(
                lambda a, b: self._compare_routes(
                    a,
                    b,
                    preference,
                )
            ),
        )

        output = []

        for index, route in enumerate(ranked, start=1):

            output.append(
                {
                    "id": f"R{index}",
                    "rank": index,
                    "waypoints": route["waypoints"],
                    "length_m": route["length_m"],
                    "min_clearance_m": route["min_clearance_m"],
                    "validation": {
                        "status": "valid",
                        "checks": {
                            "obstacle_clearance": True,
                            "bounds": True,
                            "altitude": True,
                            "distance": True,
                        },
                    },
                }
            )

        return output

    # ---------------------------------------------------------
    # Main planning loop
    # ---------------------------------------------------------

    def _generate_and_validate(
        self,
        instruction: str,
        scene: dict[str, Any],
    ) -> tuple[list[dict[str, Any]], int, str | None]:

        accepted_routes: list[dict[str, Any]] = []

        attempts = 0
        consecutive_tool_failures = 0
        tool_selection: dict[str, Any] | None = None

        while attempts < self.MAX_ATTEMPTS:

            if len(accepted_routes) >= self.MAX_ROUTES:
                break

            attempts += 1

            try:
                # Ask the LLM to select the appropriate tool once.
                # Python supplies the trusted scene arguments.
                if tool_selection is None:

                    self.logger.log(
                        "tool_selection_requested",
                        scene_id=scene.get("id"),
                        attempt=attempts,
                    )
                    tool_selection = self.tool_selector.select_tool(
                        instruction=instruction,
                        scene=scene,
                    )
                    self.logger.log(
                        "tool_selection_decision",
                        scene_id=scene.get("id"),
                        selected_tool=tool_selection.get("tool_name"),
                        reason=tool_selection.get("reason"),
                    )

                    if tool_selection["tool_name"] != "generate_routes":
                        raise ToolSelectionError(
                            "The planning request requires the "
                            "generate_routes tool."
                        )

                # One generator invocation plus candidate validation
                # constitutes one planning attempt.
                self.logger.log(
                    "tool_call",
                    tool=tool_selection.get("tool_name"),
                    scene_id=scene.get("id"),
                    attempt=attempts,
                )
                candidates = self.tool_selector.execute_selection(
                    tool_selection
                )
                self.logger.log(
                    "tool_result",
                    tool=tool_selection.get("tool_name"),
                    candidate_count=len(candidates) if isinstance(candidates, list) else None,
                )

                consecutive_tool_failures = 0

                if not isinstance(candidates, list):
                    raise ToolRegistryError(
                        "Route generator did not return a list."
                    )

                for candidate in candidates:

                    if len(accepted_routes) >= self.MAX_ROUTES:
                        break

                    validated = self._validate_candidate(
                        candidate,
                        scene,
                    )

                    if validated is None:
                        continue

                    # A candidate must be distinct from every
                    # previously accepted route.
                    is_distinct = all(
                        routes_are_distinct(
                            validated["waypoints"],
                            existing["waypoints"],
                        )
                        for existing in accepted_routes
                    )

                    if not is_distinct:
                        continue

                    accepted_routes.append(validated)
                    self.logger.log(
                        "route_accepted",
                        scene_id=scene.get("id"),
                        route_count=len(accepted_routes),
                        length_m=validated["length_m"],
                        min_clearance_m=validated["min_clearance_m"],
                    )

            except ToolSelectionError as exc:
                self.logger.log("tool_selection_failure", error=str(exc), attempt=attempts)
                raise

            except Exception as exc:

                consecutive_tool_failures += 1
                self.logger.log(
                    "tool_failure_retry",
                    error=str(exc),
                    attempt=attempts,
                    retry_number=consecutive_tool_failures,
                    retry_limit=self.MAX_TOOL_RETRIES,
                )

                if consecutive_tool_failures > self.MAX_TOOL_RETRIES:
                    return accepted_routes, attempts, str(exc)

                # Each retry consumes another planning attempt.
                # The loop stops automatically at MAX_ATTEMPTS.
                if attempts >= self.MAX_ATTEMPTS:
                    return accepted_routes, attempts, str(exc)

                continue

        return accepted_routes, attempts, None

    # ---------------------------------------------------------
    # Result construction
    # ---------------------------------------------------------

    @staticmethod
    def _base_result(
        request: str,
        scene_id: str,
        preference: str | None,
        constraints: dict[str, Any] | None,
        attempts: int,
    ) -> dict[str, Any]:

        return {
            "schema_version": "1.0",
            "scene_id": scene_id,
            "request": request,
            "status": "error",
            "preference": preference,
            "constraints_applied": constraints,
            "routes": [],
            "recommended_route_id": None,
            "attempts": attempts,
            "max_attempts": 12,
            "explanation": "The navigation request could not be completed.",
        }

    def _error_result(
        self,
        request: str,
        scene_id: str,
        code: str,
        message: str,
        attempts: int = 0,
    ) -> dict[str, Any]:

        self.logger.log(
            "final_decision",
            scene_id=scene_id,
            status="error",
            error_code=code,
            error_message=str(message),
            attempts=attempts,
        )

        result = self._base_result(
            request=request,
            scene_id=scene_id,
            preference=None,
            constraints=None,
            attempts=attempts,
        )

        result["error"] = {
            "code": code,
            "message": str(message),
        }

        result["explanation"] = (
            f"Navigation failed: {message}"
        )

        return result

    def _build_success_or_partial_result(
        self,
        request: str,
        scene: dict[str, Any],
        preference: str,
        accepted_routes: list[dict[str, Any]],
        attempts: int,
    ) -> dict[str, Any]:

        ranked_routes = self._rank_routes(
            accepted_routes,
            preference,
        )

        if len(ranked_routes) == 3:

            status = "ok"
            shortfall = None

        else:

            status = "partial"

            shortfall = {
                "kind": "budget_exhausted",
                "code": "SEARCH_BUDGET_EXHAUSTED",
                "reason": (
                    f"Only {len(ranked_routes)} distinct valid routes "
                    f"were found within the planning budget of "
                    f"{self.MAX_ATTEMPTS} attempts."
                ),
            }

        recommended_id = (
            ranked_routes[0]["id"]
            if ranked_routes
            else None
        )

        self.logger.log(
            "route_ranking_decision",
            scene_id=scene.get("id"),
            preference=preference,
            ranked_routes=[
                {
                    "id": route["id"],
                    "rank": route["rank"],
                    "length_m": route["length_m"],
                    "min_clearance_m": route["min_clearance_m"],
                }
                for route in ranked_routes
            ],
            recommended_route_id=recommended_id,
        )

        if ranked_routes:

            recommended = ranked_routes[0]

            explanation = (
                f"Found {len(ranked_routes)} distinct valid route(s). "
                f"Recommended route {recommended['id']} has length "
                f"{recommended['length_m']:.3f} m and minimum clearance "
                f"{recommended['min_clearance_m']:.3f} m, using the "
                f"{preference} preference."
            )

        else:

            explanation = (
                "No valid routes were generated during the planning "
                "budget."
            )

        result = {
            "schema_version": "1.0",
            "scene_id": scene["id"],
            "request": request,
            "status": status,
            "preference": preference,
            "constraints_applied": self._get_constraints(scene),
            "routes": ranked_routes,
            "recommended_route_id": recommended_id,
            "attempts": attempts,
            "max_attempts": self.MAX_ATTEMPTS,
            "explanation": explanation,
        }

        if shortfall is not None:
            result["shortfall"] = shortfall

        if self.rejected_routes:
            result["rejected_routes"] = copy.deepcopy(
                self.rejected_routes
            )

        return result

    # ---------------------------------------------------------
    # Public entry point
    # ---------------------------------------------------------

    def run(
        self,
        request: str,
        scene_path: str | Path,
        session_path: str | Path | None = None,
    ) -> dict[str, Any]:
        """
        Execute one complete navigation request.

        The caller can save the returned dictionary as JSON.
        """

        self.rejected_routes = []
        self.logger.log("request_started", request=str(request))

        if not isinstance(request, str) or not request.strip():

            return self._error_result(
                request=str(request),
                scene_id="unknown",
                code="MALFORMED_INPUT",
                message="The request must be a non-empty string.",
            )

        # 1. Load the initial scene or restore a saved session.
        try:

            scene = self._load_initial_scene(
                scene_path,
                session_path,
            )

        except Exception as exc:

            return self._error_result(
                request=request,
                scene_id="unknown",
                code="MALFORMED_INPUT",
                message=f"Could not load the initial scene: {exc}",
            )

        # 2. Interpret the natural-language request.
        try:

            parsed = self.parser.parse(request)

        except Exception as exc:

            return self._error_result(
                request=request,
                scene_id=scene["id"],
                code="LLM_FAILURE",
                message=f"Instruction parsing failed: {exc}",
            )

        if not isinstance(parsed, dict):

            return self._error_result(
                request=request,
                scene_id=scene["id"],
                code="LLM_FAILURE",
                message="The instruction parser returned an invalid result.",
            )

        # 3. Switch scenes only using trusted local datasets.
        try:

            scene = self._switch_to_requested_scene(
                parsed.get("scene_id")
            )

            # 4. Apply only explicitly requested constraints.
            scene = self.scene_manager.update_from_instruction(
                parsed
            )

            if session_path is not None:
                self.scene_manager.save_session(session_path)

        except Exception as exc:

            return self._error_result(
                request=request,
                scene_id=scene["id"],
                code="MALFORMED_INPUT",
                message=f"Could not apply the requested scene or constraints: {exc}",
            )

        preference = parsed.get(
            "preference",
            scene["preference"],
        )

        if preference is None:
            preference = scene["preference"]

        if preference not in {"shortest", "clearance"}:

            return self._error_result(
                request=request,
                scene_id=scene["id"],
                code="MALFORMED_INPUT",
                message=f"Unsupported route preference: {preference}",
            )

        constraints = self._get_constraints(scene)
        self.logger.log(
            "scene_and_constraints_applied",
            scene_id=scene.get("id"),
            preference=preference,
            constraints=constraints,
        )

        # 5. Check whether infeasibility can be proved without
        #    wasting route-generation attempts.
        proof = self._prove_infeasibility(scene)

        if proof is not None:

            result = {
                "schema_version": "1.0",
                "scene_id": scene["id"],
                "request": request,
                "status": "infeasible",
                "preference": preference,
                "constraints_applied": constraints,
                "routes": [],
                "recommended_route_id": None,
                "attempts": 0,
                "max_attempts": self.MAX_ATTEMPTS,
                "shortfall": proof,
                "explanation": proof["reason"],
            }

            if session_path is not None:
                self.scene_manager.save_session(session_path)

            self.logger.log(
                "final_decision",
                scene_id=scene["id"],
                status="infeasible",
                route_count=0,
                attempts=0,
                reason=proof.get("reason"),
            )
            return result

        # 6. Generate and validate candidates.
        try:

            accepted_routes, attempts, tool_error = (
                self._generate_and_validate(
                    instruction=request,
                    scene=scene,
                )
            )

        except ToolSelectionError as exc:

            return self._error_result(
                request=request,
                scene_id=scene["id"],
                code="LLM_FAILURE",
                message=f"Tool selection failed: {exc}",
            )

        except Exception as exc:

            return self._error_result(
                request=request,
                scene_id=scene["id"],
                code="TOOL_FAILURE",
                message=f"Navigation tool execution failed: {exc}",
            )

        # An unrecovered tool failure is an error, not a fabricated
        # partial or successful result.
        if tool_error is not None:

            return self._error_result(
                request=request,
                scene_id=scene["id"],
                code="TOOL_FAILURE",
                message=tool_error,
                attempts=attempts,
            )

        # 7. Return not_found only when no route was found and
        #    the planning budget was exhausted without proof.
        if not accepted_routes:

            result = {
                "schema_version": "1.0",
                "scene_id": scene["id"],
                "request": request,
                "status": "not_found",
                "preference": preference,
                "constraints_applied": constraints,
                "routes": [],
                "recommended_route_id": None,
                "attempts": attempts,
                "max_attempts": self.MAX_ATTEMPTS,
                "shortfall": {
                    "kind": "budget_exhausted",
                    "code": "SEARCH_BUDGET_EXHAUSTED",
                    "reason": (
                        f"No valid route was found after "
                        f"{attempts} planning attempt(s). "
                        f"Infeasibility could not be proven."
                    ),
                },
                "explanation": (
                    "No valid route was found within the planning "
                    "budget. This does not prove that a feasible "
                    "route does not exist."
                ),
            }

            if self.rejected_routes:
                result["rejected_routes"] = copy.deepcopy(
                    self.rejected_routes
                )

            self.logger.log(
                "final_decision",
                scene_id=scene["id"],
                status="not_found",
                route_count=0,
                attempts=attempts,
            )
            return result

        # 8. Rank routes and construct the final result.
        result = self._build_success_or_partial_result(
            request=request,
            scene=scene,
            preference=preference,
            accepted_routes=accepted_routes,
            attempts=attempts,
        )

        # 9. Persist the updated scene session.
        if session_path is not None:
            self.scene_manager.save_session(session_path)

        self.logger.log(
            "final_decision",
            scene_id=scene["id"],
            status=result.get("status"),
            route_count=len(result.get("routes", [])),
            recommended_route_id=result.get("recommended_route_id"),
            attempts=result.get("attempts"),
        )
        return result
