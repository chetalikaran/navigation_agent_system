import json
from pathlib import Path

import pytest

from agent.orchestrator import NavigationOrchestrator


PROJECT_ROOT = Path(__file__).resolve().parents[1]
DATASETS = PROJECT_ROOT / "datasets"


class FakeParser:
    def parse(self, request):
        text = request.lower()

        if "case b" in text:
            return {"scene_id": "B", "preference": "shortest"}

        return {"scene_id": None, "preference": "shortest"}


class FakeSelector:
    def __init__(self, candidates=None, failures=0):
        self.candidates = candidates
        self.failures = failures
        self.calls = 0

    def select_tool(self, instruction, scene):
        return {
            "tool_name": "generate_routes",
            "reason": "Test selection",
            "arguments": {"scene": scene},
        }

    def execute_selection(self, selection):
        self.calls += 1

        if self.calls <= self.failures:
            raise RuntimeError("Simulated tool failure")

        if self.candidates is None:
            from tools.route_generator import generate_routes
            return generate_routes(**selection["arguments"])

        return self.candidates


def make_agent(candidates=None, failures=0):
    selector = FakeSelector(candidates, failures)

    agent = NavigationOrchestrator(
        parser=FakeParser(),
        tool_selector=selector,
    )

    return agent, selector


def test_successful_navigation():
    with open(PROJECT_ROOT / "results" / "result_A.json", encoding="utf-8") as file:
        saved_result = json.load(file)

    candidates = [
        route["waypoints"]
        for route in saved_result["routes"]
    ]

    agent, _ = make_agent(candidates=candidates)

    result = agent.run(
        "Find three routes and recommend the shortest.",
        DATASETS / "case_a.json",
    )

    assert result["status"] == "ok", result.get("error")
    assert len(result["routes"]) == 3
    assert result["recommended_route_id"] is not None


def test_invalid_route_is_rejected():
    agent, _ = make_agent(
        candidates=[
            [[-100, 0, 0], [0, 0, 0]]
        ]
    )

    result = agent.run(
        "Find three routes and recommend the shortest.",
        DATASETS / "case_a.json",
    )

    assert result["status"] != "ok"
    assert len(result["routes"]) == 0
    assert result.get("rejected_routes")


def test_infeasible_scene():
    agent, selector = make_agent()

    result = agent.run(
        "Find three routes and recommend the shortest.",
        DATASETS / "case_c.json",
    )

    assert result["status"] == "infeasible"
    assert result["routes"] == []
    assert result["attempts"] == 0
    assert selector.calls == 0


def test_malformed_request():
    agent, _ = make_agent()

    result = agent.run(
        "",
        DATASETS / "case_a.json",
    )

    assert result["status"] == "error"
    assert result["error"]["code"] == "MALFORMED_INPUT"


def test_simulated_tool_failure_retries():
    agent, selector = make_agent(
        candidates=[],
        failures=2,
    )

    result = agent.run(
        "Find three routes and recommend the shortest.",
        DATASETS / "case_a.json",
    )

    assert selector.calls >= 3
    assert result["status"] in {"partial", "not_found"}
    assert result["attempts"] >= 3

