
from __future__ import annotations

import json
import re
from typing import Any

from agent.llm_client import LLMClient
from tools.tool_registry import ToolRegistry


class ToolSelectionError(Exception):
    """Raised when tool selection fails."""


SYSTEM_PROMPT = """
You are the tool-selection component of a 3D drone navigation agent.

Choose exactly one tool from the available tools.

Rules:
1. Select only a tool from the supplied list.
2. If no candidate routes have been generated yet, ALWAYS choose generate_routes.
3. Choose validate_route only when actual candidate routes are supplied.
4. Do not calculate routes yourself.
5. Do not generate tool arguments.
6. Do not invent tool names.
7. Return only valid JSON.

Required response format:

{
    "tool_name": "generate_routes",
    "reason": "Short explanation"
}

Do not include an arguments field.
"""


class ToolSelector:

    def __init__(
        self,
        registry: ToolRegistry | None = None,
        llm_client: LLMClient | None = None,
    ):
        self.registry = registry or ToolRegistry()
        self.llm = llm_client or LLMClient()

    @staticmethod
    def _extract_json(response: str) -> dict[str, Any]:

        if not isinstance(response, str) or not response.strip():
            raise ToolSelectionError("Empty LLM response.")

        cleaned = response.strip()

        cleaned = re.sub(
            r"^```(?:json)?\s*",
            "",
            cleaned,
            flags=re.IGNORECASE,
        )

        cleaned = re.sub(r"\s*```$", "", cleaned)

        try:
            result = json.loads(cleaned)
        except json.JSONDecodeError as exc:
            raise ToolSelectionError(
                f"Invalid JSON from LLM: {exc}"
            ) from exc

        if not isinstance(result, dict):
            raise ToolSelectionError(
                "LLM response must be a JSON object."
            )

        return result

    def select_tool(
        self,
        instruction: str,
        scene: dict[str, Any],
        routes: list[list[list[float]]] | None = None,
    ) -> dict[str, Any]:

        if not isinstance(instruction, str) or not instruction.strip():
            raise ToolSelectionError("Instruction cannot be empty.")

        if not isinstance(scene, dict):
            raise ToolSelectionError("Scene must be a dictionary.")

        available_tools = self.registry.list_tools()

        context = {
            "instruction": instruction,
            "available_tools": [
                {
                    "name": tool["name"],
                    "description": tool["description"],
                }
                for tool in available_tools
            ],
            "routes_already_generated": routes is not None,
            "route_count": len(routes) if routes is not None else 0,
        }

        response = self.llm.chat(
            system_prompt=SYSTEM_PROMPT,
            user_prompt=json.dumps(context, indent=2),
            temperature=0.0,
        )

        selection = self._extract_json(response)

        if set(selection.keys()) != {"tool_name", "reason"}:
            raise ToolSelectionError(
                "Expected exactly tool_name and reason."
            )

        tool_name = selection["tool_name"]
        reason = selection["reason"]

        if not isinstance(tool_name, str):
            raise ToolSelectionError("tool_name must be a string.")

        if not isinstance(reason, str):
            raise ToolSelectionError("reason must be a string.")

        # Routes must be generated before any candidate can be validated.
        if not routes and tool_name == "validate_route":
            tool_name = "generate_routes"
            reason = (
                "No candidate routes exist yet; generate routes before "
                "validating them."
            )

        self.registry.get_tool(tool_name)

        # Python supplies trusted arguments.
        # The LLM only selects the tool.
        if tool_name == "generate_routes":
            arguments = {
                "scene": scene,
            }

        elif tool_name == "validate_route":
            if not routes:
                raise ToolSelectionError(
                    "Cannot validate: no candidate routes provided."
                )

            arguments = {
                "route": routes[0],
                "scene": scene,
            }

        else:
            raise ToolSelectionError(
                f"No argument mapping defined for {tool_name}."
            )

        return {
            "tool_name": tool_name,
            "arguments": arguments,
            "reason": reason,
        }

    def execute_selection(
        self,
        selection: dict[str, Any],
    ) -> Any:

        if not isinstance(selection, dict):
            raise ToolSelectionError("Invalid selection.")

        return self.registry.execute(
            selection["tool_name"],
            selection["arguments"],
        )
