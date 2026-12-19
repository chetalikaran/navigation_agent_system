
from __future__ import annotations

from typing import Any, Callable

from tools.route_generator import generate_routes
from tools.route_validator import validate_route


class ToolRegistryError(Exception):
    """Raised when a tool cannot be registered or executed."""


class ToolRegistry:
    """
    Central registry for deterministic navigation tools.

    The LLM can select tools through the agent, but the actual
    calculations are always performed by Python functions.
    """

    def __init__(self):
        self._tools: dict[str, dict[str, Any]] = {}
        self._register_default_tools()

    def register(
        self,
        name: str,
        description: str,
        function: Callable[..., Any],
        parameters: dict[str, Any],
    ) -> None:
        """Register a callable tool with its description and schema."""

        if not isinstance(name, str) or not name.strip():
            raise ToolRegistryError("Tool name must be non-empty.")

        if name in self._tools:
            raise ToolRegistryError(f"Tool already registered: {name}")

        if not callable(function):
            raise ToolRegistryError(f"Tool '{name}' is not callable.")

        if not isinstance(parameters, dict):
            raise ToolRegistryError(
                "Tool parameters must be a dictionary."
            )

        self._tools[name] = {
            "name": name,
            "description": description,
            "function": function,
            "parameters": parameters,
        }

    def _register_default_tools(self) -> None:
        """Register the project's navigation tools."""

        self.register(
            name="generate_routes",
            description=(
                "Generate up to three candidate 3D navigation routes "
                "between the scene start and goal while avoiding obstacles."
            ),
            function=generate_routes,
            parameters={
                "type": "object",
                "properties": {
                    "scene": {
                        "type": "object",
                        "description": "Complete navigation scene.",
                    }
                },
                "required": ["scene"],
                "additionalProperties": False,
            },
        )

        self.register(
            name="validate_route",
            description=(
                "Validate a candidate route against scene bounds, "
                "altitude, obstacle clearance and maximum distance."
            ),
            function=validate_route,
            parameters={
                "type": "object",
                "properties": {
                    "route": {
                        "type": "array",
                        "description": "Ordered 3D route waypoints.",
                    },
                    "scene": {
                        "type": "object",
                        "description": "Complete navigation scene.",
                    },
                },
                "required": ["route", "scene"],
                "additionalProperties": False,
            },
        )

    def get_tool(self, name: str) -> dict[str, Any]:
        """Retrieve a registered tool."""

        if name not in self._tools:
            raise ToolRegistryError(f"Unknown tool: {name}")

        return self._tools[name]

    def list_tools(self) -> list[dict[str, Any]]:
        """Return tool descriptions without exposing Python functions."""

        return [
            {
                "name": tool["name"],
                "description": tool["description"],
                "parameters": tool["parameters"],
            }
            for tool in self._tools.values()
        ]

    def execute(self, name: str, arguments: dict[str, Any]) -> Any:
        """Execute a registered deterministic tool."""

        tool = self.get_tool(name)

        if not isinstance(arguments, dict):
            raise ToolRegistryError(
                "Tool arguments must be provided as a dictionary."
            )

        required = set(tool["parameters"].get("required", []))
        properties = set(
            tool["parameters"].get("properties", {}).keys()
        )

        missing = required - set(arguments.keys())

        if missing:
            raise ToolRegistryError(
                f"Missing arguments for '{name}': {sorted(missing)}"
            )

        if tool["parameters"].get("additionalProperties") is False:
            extra = set(arguments.keys()) - properties

            if extra:
                raise ToolRegistryError(
                    f"Unexpected arguments for '{name}': {sorted(extra)}"
                )

        try:
            return tool["function"](**arguments)
        except Exception as exc:
            raise ToolRegistryError(
                f"Tool '{name}' execution failed: {exc}"
            ) from exc
