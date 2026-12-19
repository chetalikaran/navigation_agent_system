
import argparse
import json
import sys
from pathlib import Path

import jsonschema

from agent.orchestrator import NavigationOrchestrator


PROJECT_ROOT = Path(__file__).resolve().parent
SCHEMA_PATH = PROJECT_ROOT / "schema" / "result.schema.json"


def load_result_schema():
    if not SCHEMA_PATH.is_file():
        raise FileNotFoundError(
            f"Result schema not found: {SCHEMA_PATH}"
        )

    with SCHEMA_PATH.open("r", encoding="utf-8") as file:
        schema = json.load(file)

    jsonschema.Draft202012Validator.check_schema(schema)
    return schema


def validate_result(result, schema):
    validator = jsonschema.Draft202012Validator(schema)

    errors = sorted(
        validator.iter_errors(result),
        key=lambda error: list(error.absolute_path)
    )

    if errors:
        print("\nRESULT SCHEMA VALIDATION FAILED:")

        for error in errors:
            location = ".".join(
                str(part) for part in error.absolute_path
            ) or "<root>"

            print(f"- {location}: {error.message}")

        return False

    print("Result schema validation: PASSED")
    return True


def write_result(result, output_path):
    output_path.parent.mkdir(parents=True, exist_ok=True)

    with output_path.open("w", encoding="utf-8") as file:
        json.dump(result, file, indent=2, ensure_ascii=False)
        file.write("\n")

    print(f"Result saved to: {output_path}")


def parse_arguments():
    parser = argparse.ArgumentParser(
        description="Vavetek Autonomous 3D Navigation AI Agent"
    )

    parser.add_argument(
        "--scene",
        required=True,
        help="Path to the input scene JSON file"
    )

    parser.add_argument(
        "--request",
        required=True,
        help="Natural-language navigation request"
    )

    parser.add_argument(
        "--out",
        required=True,
        help="Path where the result JSON will be saved"
    )

    parser.add_argument(
        "--session",
        default=None,
        help="Optional path for persistent session state"
    )

    return parser.parse_args()


def main():
    args = parse_arguments()

    scene_path = Path(args.scene).resolve()
    output_path = Path(args.out).resolve()

    session_path = (
        Path(args.session).resolve()
        if args.session
        else None
    )

    if not scene_path.is_file():
        print(f"ERROR: Scene file not found: {scene_path}")
        return 1

    try:
        schema = load_result_schema()

        orchestrator = NavigationOrchestrator()

        result = orchestrator.run(
            request=args.request,
            scene_path=str(scene_path),
            session_path=(
                str(session_path) if session_path else None
            )
        )

        if not isinstance(result, dict):
            print("ERROR: Orchestrator did not return a JSON object.")
            return 1

        if not validate_result(result, schema):
            print(
                "Result was not saved because it does not "
                "conform to the required schema."
            )
            return 1

        write_result(result, output_path)

        print("\n========== NAVIGATION RESULT ==========")
        print(f"Scene: {result.get('scene_id')}")
        print(f"Status: {result.get('status')}")
        print(f"Routes found: {len(result.get('routes', []))}")
        print(
            f"Recommended route: "
            f"{result.get('recommended_route_id')}"
        )
        print(
            f"Planning attempts: {result.get('attempts')}/"
            f"{result.get('max_attempts')}"
        )
        print("=======================================")

        return 0

    except jsonschema.SchemaError as exc:
        print(f"ERROR: Invalid result schema: {exc.message}")
        return 1

    except Exception as exc:
        print(f"ERROR: Navigation execution failed: {exc}")
        return 1


if __name__ == "__main__":
    sys.exit(main())
