"""Check a result file against the rules of the subject.

Run it with ``make validate`` or ``uv run python -m src.validate``.
"""

import argparse
import sys
from pathlib import Path
from typing import Any, Optional, Sequence

from .files import (
    DEFAULT_FUNCTIONS,
    DEFAULT_INPUT,
    DEFAULT_OUTPUT,
    DataFileError,
    load_functions,
    load_prompts,
    load_results,
)
from .models import FunctionDefinition, ParameterSpec, type_label

RESULT_KEYS = frozenset({"prompt", "name", "parameters"})


def _type_matches(value: Any, spec: ParameterSpec) -> bool:
    """Tell whether a JSON value has the type declared in the schema."""
    kind = spec.type.lower()
    if kind == "number":
        return isinstance(value, (int, float)) and not isinstance(value, bool)
    if kind == "integer":
        return isinstance(value, int) and not isinstance(value, bool)
    if kind == "string":
        return isinstance(value, str)
    if kind == "boolean":
        return isinstance(value, bool)
    if kind == "array":
        return isinstance(value, list) and (
            spec.items is None
            or all(_type_matches(item, spec.items) for item in value)
        )
    if kind == "object":
        if not isinstance(value, dict):
            return False
        if spec.properties is None:
            return True
        return set(value) == set(spec.properties) and all(
            _type_matches(value[key], sub)
            for key, sub in spec.properties.items()
        )
    return True


def validate_results(
    functions: list[FunctionDefinition],
    results: list[Any],
    prompts: Optional[list[str]] = None,
) -> list[str]:
    """Return the list of problems found (empty when the file is valid).

    Checks that every entry has exactly the keys ``prompt``, ``name`` and
    ``parameters``, that the function exists, that its parameters are all
    present, with no extra one, and that each value has the declared type.
    When ``prompts`` is given, also checks one entry per prompt, in order.
    """
    problems: list[str] = []
    by_name = {function.name: function for function in functions}
    if prompts is not None and len(prompts) != len(results):
        problems.append(
            f"{len(results)} result(s) for {len(prompts)} prompt(s)"
        )
    for index, entry in enumerate(results):
        tag = f"entry #{index}"
        if not isinstance(entry, dict):
            problems.append(f"{tag}: must be a JSON object")
            continue
        if set(entry) != RESULT_KEYS:
            problems.append(
                f"{tag}: keys must be exactly prompt, name, parameters "
                f"(found: {', '.join(sorted(map(str, entry)))})"
            )
        if not isinstance(entry.get("prompt"), str):
            problems.append(f"{tag}: 'prompt' must be a string")
        elif (
            prompts is not None
            and index < len(prompts)
            and entry["prompt"] != prompts[index]
        ):
            problems.append(f"{tag}: 'prompt' differs from the input prompt")
        name = entry.get("name")
        function = by_name.get(name) if isinstance(name, str) else None
        if function is None:
            problems.append(f"{tag}: unknown function {name!r}")
            continue
        params = entry.get("parameters")
        if not isinstance(params, dict):
            problems.append(f"{tag}: 'parameters' must be an object")
            continue
        missing = [key for key in function.parameters if key not in params]
        extra = [key for key in params if key not in function.parameters]
        if missing:
            problems.append(f"{tag}: missing parameter(s) {missing}")
        if extra:
            problems.append(f"{tag}: unexpected parameter(s) {extra}")
        for key, spec in function.parameters.items():
            if key in params and not _type_matches(params[key], spec):
                problems.append(
                    f"{tag}: '{key}' must be of type {type_label(spec)}, "
                    f"got {params[key]!r}"
                )
    return problems


def main(argv: Optional[Sequence[str]] = None) -> int:
    """Validate a result file; return 0 when it is valid."""
    parser = argparse.ArgumentParser(
        prog="python -m src.validate",
        description="Validate a result file against the functions "
        "definition and the prompts file.",
    )
    parser.add_argument(
        "--functions_definition", type=Path, default=DEFAULT_FUNCTIONS
    )
    parser.add_argument("--input", type=Path, default=DEFAULT_INPUT)
    parser.add_argument("--output", type=Path, default=DEFAULT_OUTPUT)
    args = parser.parse_args(argv)
    try:
        functions = load_functions(args.functions_definition)
        prompts = [item.prompt for item in load_prompts(args.input)]
        results = load_results(args.output)
    except DataFileError as exc:
        print(f"Error: {exc}", file=sys.stderr)
        return 1
    problems = validate_results(functions, results, prompts)
    for problem in problems:
        print(f"Invalid: {problem}", file=sys.stderr)
    if problems:
        return 1
    print(f"OK: {len(results)} result(s) match the schema.")
    return 0


if __name__ == "__main__":
    sys.exit(main())
