"""Tests of the constrained decoder."""

import json
from pathlib import Path
from typing import Any

import pytest

from src.decoder import ConstrainedDecoder, DecodingError
from src.models import FunctionDefinition
from src.vocabulary import Vocabulary

from .fakes import FakeLLM, make_functions, make_vocab_file


def _decoder(
    tmp_path: Path, targets: dict[str, str]
) -> ConstrainedDecoder:
    path = make_vocab_file(tmp_path / "vocab.json")
    model = FakeLLM(path, targets)
    return ConstrainedDecoder(
        model, Vocabulary.from_file(path), make_functions()
    )


def _call(name: str, params: dict[str, Any]) -> str:
    return json.dumps({"name": name, "parameters": params})


def test_numbers(tmp_path: Path) -> None:
    target = _call("fn_add_numbers", {"a": 265, "b": 3.5})
    decoder = _decoder(tmp_path, {"sum": target})
    result = decoder.decode("sum")
    assert result.name == "fn_add_numbers"
    assert result.parameters == {"a": 265.0, "b": 3.5}
    assert all(isinstance(v, float) for v in result.parameters.values())


def test_string(tmp_path: Path) -> None:
    target = _call("fn_greet", {"name": "shrek"})
    result = _decoder(tmp_path, {"hi": target}).decode("hi")
    assert result.name == "fn_greet"
    assert result.parameters == {"name": "shrek"}


def test_empty_string(tmp_path: Path) -> None:
    target = _call("fn_greet", {"name": ""})
    result = _decoder(tmp_path, {"hi": target}).decode("hi")
    assert result.parameters == {"name": ""}


def test_integer_and_boolean(tmp_path: Path) -> None:
    targets = {
        "even": _call("fn_is_even", {"n": -12}),
        "flag": _call("fn_flag", {"on": True}),
    }
    decoder = _decoder(tmp_path, targets)
    even = decoder.decode("even")
    assert even.parameters == {"n": -12}
    assert isinstance(even.parameters["n"], int)
    assert decoder.decode("flag").parameters == {"on": True}


@pytest.mark.parametrize("seed", range(30))
def test_random_model_still_gives_valid_output(
    tmp_path: Path, seed: int
) -> None:
    path = make_vocab_file(tmp_path / "vocab.json")
    functions = make_functions()
    decoder = ConstrainedDecoder(
        FakeLLM(path, seed=seed), Vocabulary.from_file(path), functions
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
    json.dumps(result.model_dump())


def test_unsupported_functions_are_skipped(tmp_path: Path) -> None:
    path = make_vocab_file(tmp_path / "vocab.json")
    odd = FunctionDefinition.model_validate(
        {"name": "fn_odd", "parameters": {"x": {"type": "array"}}}
    )
    decoder = ConstrainedDecoder(
        FakeLLM(path), Vocabulary.from_file(path), [odd, *make_functions()]
    )
    assert decoder.skipped == ["fn_odd"]
    with pytest.raises(DecodingError):
        ConstrainedDecoder(FakeLLM(path), Vocabulary.from_file(path), [odd])
