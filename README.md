# VAVETEK Autonomous 3D Navigation AI Agent

An autonomous 3D drone navigation agent developed for the VAVETEK technical assessment.

The system interprets natural-language navigation instructions, selects navigation tools through an LLM, generates candidate routes using deterministic Python algorithms, validates routes against environmental constraints, and recommends routes according to the requested preference.

The drone is modelled as a point in 3D space, and routes are represented as polylines consisting of straight-line segments.

## Features

- Natural-language navigation instruction parsing.
- LLM-driven navigation tool selection.
- 3D path planning using A* search.
- Multiple alternative route generation.
- Obstacle and environment-boundary avoidance.
- Minimum obstacle-clearance validation.
- Altitude and maximum-distance constraint enforcement.
- Shortest-distance and maximum-clearance route ranking.
- Session-based constraint persistence and replanning.
- Early detection of provably infeasible navigation scenarios.
- Bounded tool-failure retries.
- Structured JSON output with JSON Schema validation.
- Structured JSONL event logging.
- Automated tests for geometry, route validation and orchestration.

## Project Architecture

```text
vavetek_navigation_agent/
│
├── agent/
│   ├── __init__.py
│   ├── event_logger.py
│   ├── instruction_parser.py
│   ├── llm_client.py
│   ├── orchestrator.py
│   ├── scene_manager.py
│   └── tool_selector.py
│
├── tools/
│   ├── __init__.py
│   ├── geometry.py
│   ├── route_generator.py
│   ├── route_validator.py
│   └── tool_registry.py
│
├── datasets/
│   ├── case_a.json
│   ├── case_b.json
│   └── case_c.json
│
├── schema/
│   └── result.schema.json
│
├── tests/
│   ├── test_geometry.py
│   ├── test_orchestrator.py
│   └── test_route_validator.py
│
├── logs/
│   └── navigation.jsonl
│
├── results/
│   ├── result_A.json
│   ├── result_B.json
│   ├── result_B_clearance.json
│   └── result_C.json
│
├── run.py
├── requirements.txt
├── .env.example
├── .gitignore
└── README.md
```

## Technology Stack

- **Language:** Python
- **Path planning:** A* search
- **Numerical computation:** NumPy
- **LLM integration:** OpenAI-compatible API / Ollama
- **Data handling:** JSON
- **Schema validation:** JSON Schema
- **Testing:** Pytest
- **Logging:** Python JSONL event logging

## Architecture and Workflow

The agent separates LLM-based tool selection from deterministic geometric computation and route validation.

```mermaid
flowchart TD
    A["Natural Language Request"] --> B["Instruction Parser"]
    B --> C["Scene Manager"]
    C --> D["Navigation Orchestrator"]
    D --> E["LLM Tool Selector"]
    E --> F["Tool Registry"]
    F --> G["3D A* Route Generator"]
    G --> H["Geometric Route Validator"]
    H --> I{"Route Valid?"}
    I -->|No| J["Record Rejection / Retry"]
    J --> D
    I -->|Yes| K["Route Ranking"]
    K --> L["JSON Result Builder"]
    L --> M["JSON Schema Validation"]
    M --> N["Save Result"]
    D --> O["Event Logger"]
    H --> O
    K --> O
```

## Setup

### 1. Navigate to the project directory

```bash
cd vavetek_navigation_agent
```

### 2. Create a virtual environment

```bash
python -m venv .venv
```

Activate it:

**Windows PowerShell**

```powershell
.venv\Scripts\Activate.ps1
```

**macOS/Linux**

```bash
source .venv/bin/activate
```

### 3. Install dependencies

```bash
pip install -r requirements.txt
```

### 4. Configure the LLM provider

Create a `.env` file using `.env.example` as the template.

For an OpenAI-compatible provider:

```env
LLM_PROVIDER=openai_compatible
LLM_BASE_URL=https://api.openai.com/v1
LLM_MODEL=gpt-4.1-mini
LLM_API_KEY=your_api_key_here
```

For Ollama:

```env
LLM_PROVIDER=ollama
LLM_BASE_URL=http://localhost:11434/v1
LLM_MODEL=your_installed_model
LLM_API_KEY=ollama
```

The provider, endpoint, model and API key are configured through environment variables. Switching providers does not require changing application code.

The actual runtime requires an available configured LLM provider. The automated tests run offline using stubbed components.

**Security:** Never include `.env` or API credentials in the submitted ZIP.

## Running the Navigation Agent

The main entry point is `run.py`.

General command:

```bash
python run.py --scene datasets/case_a.json --request "Find three routes and recommend the shortest." --out results/output.json
```

### Required assessment runs

Run the following commands from the project root.

**Case A — Generate three routes**

```powershell
python run.py --scene datasets/case_a.json --request "Find three routes and recommend the shortest." --out results/result_A.json --session session.json
```

**Case B — Change obstacles and altitude while retaining the session**

```powershell
python run.py --scene datasets/case_a.json --request "Use case B obstacles and limit altitude to 4 m." --out results/result_B.json --session session.json
```

**Case B — Recommend the route with greatest clearance**

```powershell
python run.py --scene datasets/case_a.json --request "Now find the route with the greatest clearance among the feasible routes." --out results/result_B_clearance.json --session session.json
```

**Case C — Detect an infeasible environment**

```powershell
python run.py --scene datasets/case_c.json --request "Find three routes and recommend the shortest." --out results/result_C.json
```

The `--session` option preserves navigation state across requests. Updated instructions modify explicitly stated constraints while retaining unspecified session constraints.

## Navigation Pipeline

1. **Instruction parsing:** Extracts explicitly specified scene identifiers, preferences and navigation constraints using deterministic parsing.
2. **Scene management:** Loads the environment and maintains navigation state across requests.
3. **Tool selection:** An LLM selects the appropriate registered navigation operation.
4. **Route generation:** The Python A* implementation generates candidate 3D routes.
5. **Geometric validation:** Candidate routes are checked against environment boundaries, obstacle clearance, altitude, distance and waypoint constraints.
6. **Retry handling:** Invalid routes and tool failures are handled through bounded retries.
7. **Route ranking:** Valid routes are ranked according to shortest-distance or maximum-clearance preference.
8. **Infeasibility detection:** The system identifies scenarios that can be proven geometrically infeasible.
9. **Output generation:** The final result is validated against the JSON schema and saved.
10. **Event logging:** Tool calls, validation outcomes, retries and final decisions are recorded in JSONL format.

## Geometric Validation

The geometry module provides:

- 3D Euclidean distance calculations.
- Point-to-axis-aligned-box distance.
- Segment-to-box minimum distance.
- Polyline length calculation.
- Minimum route-clearance calculation.
- Environment-boundary checks.

The route validator checks:

- Start and goal consistency.
- Waypoint validity.
- Environment boundaries.
- Obstacle clearance.
- Maximum altitude.
- Maximum route distance.
- Continuous segment collision and clearance constraints.
- Maximum waypoint count.

## Agent Reliability

The orchestrator maintains navigation state and handles failures through bounded execution limits.

- Maximum planning attempts: 12 per request.
- Maximum retries for a failed tool call: 3.
- Invalid candidate routes are rejected rather than accepted.
- Proven infeasibility is distinguished from an unsuccessful search.
- Final outputs are validated against the result schema.

The event logger writes structured events to:

```text
logs/navigation.jsonl
```

Each event is stored as a separate JSON line and can be inspected using standard JSON tools.

## Assessment Scenarios and Results

| Scenario | Expected behavior | Verified result |
|---|---|---|
| Case A | Generate three feasible routes | 3 valid routes |
| Case B | Replan with additional obstacle and altitude constraints | 3 valid routes |
| Case B clearance | Rank routes by maximum clearance | Clearance preference applied |
| Case C | Prove the wall blocks navigation | Infeasible, 0 routes |

The generated outputs are stored in `results/`.

## Running Tests

Run the complete automated test suite:

```bash
python -m pytest tests -v
```

Or use the shorter command:

```bash
python -m pytest -q
```

The test suite covers:

- 3D geometric calculations.
- Obstacle and route validation.
- Invalid route rejection.
- Successful navigation orchestration.
- Infeasible scene handling.
- Malformed request handling.
- Simulated tool failures and retry behavior.

**Latest verified test result: 19 passed.**

The tests use stubbed components and route fixtures where appropriate, so they do not require live LLM API calls.

## Output Format

The output contract is defined in:

```text
schema/result.schema.json
```

A successful result includes:

- Scene identifier.
- Navigation status.
- Applied constraints.
- Candidate routes and waypoints.
- Route lengths.
- Minimum obstacle clearances.
- Individual validation results.
- Recommended route identifier.
- Planning attempts.
- Explanation.

An infeasible result includes an explanation and proof classification when the system can establish that no valid route exists.

## Modelling Assumptions

- The drone is represented as a point rather than a physical volume.
- Obstacles are represented as axis-aligned bounding boxes.
- The environment remains static during planning.
- Routes consist of straight-line segments.
- Collision and clearance checks are geometric.
- Route generation uses a discretized 3D search space.
- The planner operates within configured search and execution limits.

## Known Limitations

- Dynamic obstacle avoidance is not implemented.
- Drone dimensions, orientation and physical dynamics are not modelled.
- A* search operates on a discretized environment and may not find a globally optimal continuous-space path.
- Search limits can prevent the planner from finding a route even when one may exist.
- Infeasibility is reported as proven only when the implemented geometric checks establish it; otherwise, the search may return `not_found`.

## Future Improvements

- Dynamic obstacle avoidance.
- Drone-volume and motion constraints.
- Adaptive search resolution.
- More advanced route optimization.
- Expanded benchmark and stress-test scenarios.
- 3D visualization of generated navigation paths.

## License

Developed as part of the VAVETEK technical assessment.
