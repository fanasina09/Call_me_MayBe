"""Tests of the result file validator."""

from typing import Any

from src.models import FunctionDefinition
from src.validate import validate_results

FUNCTIONS = [
    FunctionDefinition.model_validate(item)
    for item in [
        {
            "name": "fn_add_numbers",
            "parameters": {"a": {"type": "number"}, "b": {"type": "number"}},
        },
        {
            "name": "fn_greet",
            "parameters": {"name": {"type": "string"}},
        },
        {
            "name": "fn_flag",
            "parameters": {
                "on": {"type": "boolean"},
                "n": {"type": "integer"},
            },
        },
    ]
]


def _entry(name: str, parameters: Any) -> dict[str, Any]:
    return {"prompt": "p", "name": name, "parameters": parameters}


def test_valid_file() -> None:
    results = [
        _entry("fn_add_numbers", {"a": 2.0, "b": 3}),
        _entry("fn_greet", {"name": "bob"}),
        _entry("fn_flag", {"on": True, "n": 4}),
    ]
    assert validate_results(FUNCTIONS, results, ["p", "p", "p"]) == []


def test_wrong_types() -> None:
    problems = validate_results(FUNCTIONS, [
        _entry("fn_add_numbers", {"a": "2", "b": True}),
        _entry("fn_flag", {"on": 1, "n": 2.5}),
    ])
    assert len(problems) == 4


def test_missing_and_extra_parameters() -> None:
    problems = validate_results(FUNCTIONS, [
        _entry("fn_add_numbers", {"a": 1.0}),
        _entry("fn_greet", {"name": "x", "extra": 1}),
    ])
    assert any("missing" in p for p in problems)
    assert any("unexpected" in p for p in problems)


def test_wrong_keys_and_unknown_function() -> None:
    bad_keys = {"prompt": "p", "name": "fn_greet", "parameters": {"name": "x"},
                "note": "extra"}
    problems = validate_results(FUNCTIONS, [
        bad_keys,
        _entry("fn_unknown", {}),
        "not an object",
    ])
    assert any("keys must be exactly" in p for p in problems)
    assert any("unknown function" in p for p in problems)
    assert any("must be a JSON object" in p for p in problems)


def test_one_entry_per_prompt_in_order() -> None:
    results = [_entry("fn_greet", {"name": "x"})]
    assert validate_results(FUNCTIONS, results, ["p", "q"]) != []
    assert validate_results(FUNCTIONS, results, ["other"]) != []
    assert validate_results(FUNCTIONS, results, ["p"]) == []
