"""Tests of input/output handling and of the whole pipeline."""

import json
import os
from pathlib import Path

import pytest

from src.cli import main, run
from src.files import DataFileError, load_functions, load_prompts

from .fakes import FakeLLM, make_vocab_file

FUNCTIONS = [
    {
        "name": "fn_greet",
        "description": "Greet a person.",
        "parameters": {"name": {"type": "string"}},
        "returns": {"type": "string"},
    }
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
    target = json.dumps({"name": "fn_greet", "parameters": {"name": "bob"}})
    vocab_path = make_vocab_file(tmp_path / "v.json")
    model = FakeLLM(vocab_path, {"Greet bob": target})
    assert run(functions, prompts, output, model) == 0
    data = json.loads(output.read_text(encoding="utf-8"))
    assert data == [
        {
            "prompt": "Greet bob",
            "name": "fn_greet",
            "parameters": {"name": "bob"},
        }
    ]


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
