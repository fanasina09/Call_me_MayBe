"""Tests of input/output handling and of the whole pipeline."""

import json
import os
from pathlib import Path

import pytest

from src.cli import main, run
from src.files import DataFileError, load_functions, load_prompts
from src.validate import main as validate_main

from .fakes import FakeLLM, Target, make_vocab_file

FUNCTIONS = [
    {
        "name": "fn_greet",
        "description": "Greet a person.",
        "parameters": {"name": {"type": "string"}},
        "returns": {"type": "string"},
    },
    {
        "name": "fn_substitute_string_with_regex",
        "description": "Replace all matches of a regex in a string.",
        "parameters": {
            "source_string": {"type": "string"},
            "regex": {"type": "string"},
            "replacement": {"type": "string"},
        },
        "returns": {"type": "string"},
    },
]


def _write(path: Path, data: object) -> Path:
    path.write_text(json.dumps(data), encoding="utf-8")
    return path


def test_missing_file(tmp_path: Path) -> None:
    with pytest.raises(DataFileError, match="not found"):
        load_functions(tmp_path / "nope.json")


def test_invalid_json(tmp_path: Path) -> None:
    bad = tmp_path / "bad.json"
    bad.write_text("[{", encoding="utf-8")
    with pytest.raises(DataFileError, match="Invalid JSON"):
        load_prompts(bad)


def test_invalid_schema(tmp_path: Path) -> None:
    with pytest.raises(DataFileError, match="entry #0"):
        load_prompts(_write(tmp_path / "p.json", [{"text": "x"}]))
    with pytest.raises(DataFileError, match="array"):
        load_prompts(_write(tmp_path / "q.json", {"prompt": "x"}))
    with pytest.raises(DataFileError, match="any function"):
        load_functions(_write(tmp_path / "f.json", []))


def test_pipeline_output_format(tmp_path: Path) -> None:
    functions = _write(tmp_path / "functions.json", FUNCTIONS)
    prompts = _write(tmp_path / "prompts.json", [{"prompt": "Greet bob"}])
    output = tmp_path / "out" / "result.json"
    targets: dict[str, Target] = {"Greet bob": ("fn_greet", {"name": "bob"})}
    model = FakeLLM(make_vocab_file(tmp_path / "v.json"), targets)
    assert run(functions, prompts, output, model) == 0
    data = json.loads(output.read_text(encoding="utf-8"))
    assert data == [
        {
            "prompt": "Greet bob",
            "name": "fn_greet",
            "parameters": {"name": "bob"},
        }
    ]


def test_pipeline_regex_is_escaped_in_the_result_file(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    request = "Replace all numbers in 'Hello 34' with NUMBERS"
    arguments = {
        "source_string": "Hello 34",
        "regex": r"\d+",
        "replacement": "NUMBERS",
    }
    functions = _write(tmp_path / "functions.json", FUNCTIONS)
    prompts = _write(tmp_path / "prompts.json", [{"prompt": request}])
    output = tmp_path / "result.json"
    targets: dict[str, Target] = {
        request: ("fn_substitute_string_with_regex", arguments)
    }
    model = FakeLLM(make_vocab_file(tmp_path / "v.json"), targets)
    assert run(functions, prompts, output, model) == 0
    text = output.read_text(encoding="utf-8")
    assert '"regex": "\\\\d+"' in text  # \d+ is written as \\d+ in JSON
    entry = json.loads(text)[0]
    assert entry["parameters"]["regex"] == r"\d+"
    assert list(entry) == ["prompt", "name", "parameters"]
    assert "LLM calls" in capsys.readouterr().out
    # The command line validator agrees.
    assert validate_main([
        "--functions_definition", str(functions),
        "--input", str(prompts),
        "--output", str(output),
    ]) == 0


def test_model_dir_sets_hf_home(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.delenv("HF_HOME", raising=False)
    cache = tmp_path / "hf"
    main([
        "--model_dir", str(cache),
        "--functions_definition", str(tmp_path / "missing.json"),
    ])
    assert os.environ["HF_HOME"] == str(cache.resolve())
    monkeypatch.delenv("HF_HOME", raising=False)


def test_main_reports_errors_without_crashing(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    code = main(["--functions_definition", str(tmp_path / "missing.json")])
    assert code == 1
    assert "Error:" in capsys.readouterr().err


@pytest.mark.parametrize("content", [[], [{"prompt": ""}], [{"prompt": "  "}]])
def test_no_prompt_is_an_error(tmp_path: Path, content: list[object]) -> None:
    path = _write(tmp_path / "prompts.json", content)
    with pytest.raises(DataFileError, match="prompt"):
        load_prompts(path)


def test_main_reports_missing_prompts(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    functions = _write(tmp_path / "f.json", FUNCTIONS)
    prompts = _write(tmp_path / "p.json", [])
    code = main([
        "--functions_definition", str(functions),
        "--input", str(prompts),
        "--output", str(tmp_path / "out.json"),
    ])
    assert code == 1
    assert "does not contain any prompt" in capsys.readouterr().err
