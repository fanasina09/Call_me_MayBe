"""Tests of the constrained decoder."""

import json
import re
from pathlib import Path
from typing import Any

import pytest

from src.decoder import (
    ConstrainedDecoder,
    DecodingError,
    regex_compiles,
    repair_regex,
)
from src.models import FunctionDefinition
from src.tokenizer import Tokenizer

from .fakes import FakeLLM, Target, make_functions, make_vocab_file


def _build(
    path: Path,
    model: FakeLLM,
    functions: list[FunctionDefinition],
    **options: Any,
) -> ConstrainedDecoder:
    return ConstrainedDecoder(
        llm=model,
        tokenizer=Tokenizer.from_files(path),
        functions=functions,
        **options,
    )


def _decoder(
    tmp_path: Path,
    targets: dict[str, Target],
    **options: Any,
) -> ConstrainedDecoder:
    path = make_vocab_file(tmp_path / "vocab.json")
    return _build(path, FakeLLM(path, targets), make_functions(), **options)


def test_numbers(tmp_path: Path) -> None:
    target = ("fn_add_numbers", {"a": 265, "b": 3.5})
    result = _decoder(tmp_path, {"sum": target}).decode("sum")
    assert result.name == "fn_add_numbers"
    assert result.parameters == {"a": 265.0, "b": 3.5}
    assert all(isinstance(v, float) for v in result.parameters.values())


def test_string(tmp_path: Path) -> None:
    target = ("fn_greet", {"name": "shrek"})
    result = _decoder(tmp_path, {"hi": target}).decode("hi")
    assert result.name == "fn_greet"
    assert result.parameters == {"name": "shrek"}


def test_empty_string(tmp_path: Path) -> None:
    target = ("fn_greet", {"name": ""})
    result = _decoder(tmp_path, {"hi": target}).decode("hi")
    assert result.parameters == {"name": ""}


def test_integer_and_boolean(tmp_path: Path) -> None:
    targets: dict[str, Target] = {
        "even": ("fn_is_even", {"n": -12}),
        "flag": ("fn_flag", {"on": True}),
    }
    decoder = _decoder(tmp_path, targets)
    even = decoder.decode("even")
    assert even.parameters == {"n": -12}
    assert isinstance(even.parameters["n"], int)
    assert decoder.decode("flag").parameters == {"on": True}


@pytest.mark.parametrize(
    "regex, replacement",
    [
        (r"\d+", "NUMBERS"),
        (r"[aeiouAEIOU]", "*"),
        (r"\s+", "_"),
        (r"(\w+)@(\w+)\.com", "<email>"),
        (r"\\", "/"),
    ],
)
def test_regex_with_backslashes(
    tmp_path: Path, regex: str, replacement: str
) -> None:
    arguments = {
        "source_string": "Hello 34 I'm 233 years old",
        "regex": regex,
        "replacement": replacement,
    }
    target = ("fn_substitute_string_with_regex", arguments)
    result = _decoder(tmp_path, {"sub": target}).decode("sub")
    assert result.name == "fn_substitute_string_with_regex"
    assert result.parameters == arguments
    # The value is a working regex and survives the JSON round trip.
    assert re.compile(str(result.parameters["regex"]))
    dumped = json.dumps(result.model_dump())
    assert json.loads(dumped)["parameters"]["regex"] == regex


def test_unclosed_regex_is_never_returned(tmp_path: Path) -> None:
    """The model wants to stop inside a ``[...]`` class: it is not allowed."""
    arguments = {"source_string": "abc", "regex": "[a-z", "replacement": "x"}
    target = ("fn_substitute_string_with_regex", arguments)
    decoder = _decoder(tmp_path, {"sub": target}, max_string_tokens=6)
    result = decoder.decode("sub")
    regex = str(result.parameters["regex"])
    assert regex.startswith("[a-z")
    assert regex_compiles(regex)


def test_repair_regex() -> None:
    assert repair_regex("[a-z") == "[a-z]"
    assert repair_regex("(ab") == "(ab)"
    assert repair_regex("a\\") == "a"
    assert repair_regex(r"\d+") == r"\d+"
    assert not regex_compiles("")
    assert not regex_compiles("(")


def test_selection_only_calls_the_model_where_names_differ(
    tmp_path: Path,
) -> None:
    decoder = _decoder(tmp_path, {"flag": ("fn_flag", {"on": True})})
    decoder.decode("flag")
    # One call to choose between the names (the "fn_" part and the end of
    # the name are forced), one for true/false (the end is forced).
    assert decoder.llm_calls == 2


def test_single_function_needs_no_selection_call(tmp_path: Path) -> None:
    path = make_vocab_file(tmp_path / "vocab.json")
    only = [f for f in make_functions() if f.name == "fn_flag"]
    targets: dict[str, Target] = {"x": ("fn_flag", {"on": False})}
    decoder = _build(path, FakeLLM(path, targets), only)
    assert decoder.decode("x").parameters == {"on": False}
    assert decoder.llm_calls == 1


def test_default_values_when_a_parameter_cannot_be_generated(
    tmp_path: Path,
) -> None:
    """A model with too few logits cannot write numbers: use defaults."""
    path = make_vocab_file(tmp_path / "vocab.json")
    only = [f for f in make_functions() if f.name == "fn_add_numbers"]
    decoder = _build(path, FakeLLM(path, size=10), only)
    result = decoder.decode("anything")
    assert result.parameters == {"a": 0.0, "b": 0.0}
    assert len(decoder.warnings) == 2


def test_selection_failure_raises(tmp_path: Path) -> None:
    path = make_vocab_file(tmp_path / "vocab.json")
    decoder = _build(path, FakeLLM(path, size=10), make_functions())
    with pytest.raises(DecodingError):
        decoder.decode("anything")


@pytest.mark.parametrize("seed", range(30))
def test_random_model_still_gives_valid_output(
    tmp_path: Path, seed: int
) -> None:
    path = make_vocab_file(tmp_path / "vocab.json")
    functions = make_functions()
    decoder = _build(
        path, FakeLLM(path, seed=seed), functions, max_string_tokens=24
    )
    result = decoder.decode("anything at all")
    by_name = {f.name: f for f in functions}
    assert result.name in by_name
    expected = by_name[result.name].parameters
    assert list(result.parameters) == list(expected)
    for key, spec in expected.items():
        value = result.parameters[key]
        if spec.type == "number":
            assert isinstance(value, float)
        elif spec.type == "integer":
            assert isinstance(value, int) and not isinstance(value, bool)
        elif spec.type == "string":
            assert isinstance(value, str)
        else:
            assert isinstance(value, bool)
    if "regex" in result.parameters:
        assert regex_compiles(str(result.parameters["regex"]))
    json.dumps(result.model_dump())


def test_unsupported_functions_are_skipped(tmp_path: Path) -> None:
    path = make_vocab_file(tmp_path / "vocab.json")
    odd = FunctionDefinition.model_validate(
        {"name": "fn_odd", "parameters": {"x": {"type": "array"}}}
    )
    decoder = _build(path, FakeLLM(path), [odd, *make_functions()])
    assert decoder.skipped == ["fn_odd"]
    with pytest.raises(DecodingError):
        _build(path, FakeLLM(path), [odd])
