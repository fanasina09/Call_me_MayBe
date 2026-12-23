"""Tests of the bonus features: nested arguments, cache, events,
visualization, recovery, resume and multi-model support."""

import io
import json
from pathlib import Path
from typing import Any

import pytest

import time

from src.cli import RunOptions, run
from src.decoder import ConstrainedDecoder, DecodingError
from src.events import GenerationEvent
from src.files import load_existing_results, write_results
from src.models import (
    FunctionCallResult,
    ParameterSpec,
    default_value,
    is_supported,
    type_label,
)
from src.prompts import build_arguments_prompt, build_selection_prompt
from src.recovery import decode_with_recovery
from src.tokenizer import Tokenizer
from src.validate import validate_results
from src.visualize import TerminalVisualizer

from .fakes import (
    FakeLLM,
    Target,
    make_functions,
    make_nested_functions,
    make_sentencepiece_vocab_file,
    make_vocab_file,
)


def _decoder(
    tmp_path: Path, targets: dict[str, Target], **options: Any
) -> ConstrainedDecoder:
    path = make_vocab_file(tmp_path / "vocab.json")
    return ConstrainedDecoder(
        llm=FakeLLM(path, targets),
        tokenizer=Tokenizer.from_files(path),
        functions=[*make_functions(), *make_nested_functions()],
        **options,
    )


# -- nested arguments -------------------------------------------------------


@pytest.mark.parametrize(
    "target",
    [
        ("fn_sum_list", {"values": [1.5, 2.0, -3.0]}),
        ("fn_sum_list", {"values": [265.0]}),
        ("fn_tag", {"tags": ["a", "bc"], "point": {"x": 1.5, "y": -2}}),
        ("fn_matrix", {"rows": [[1, 2], [30, 4], [5]]}),
    ],
)
def test_nested_arguments(tmp_path: Path, target: Target) -> None:
    result = _decoder(tmp_path, {"go": target}).decode("go")
    assert result.name == target[0]
    assert result.parameters == target[1]


def test_array_length_is_capped(tmp_path: Path) -> None:
    target = ("fn_sum_list", {"values": [1.0] * 10})
    decoder = _decoder(tmp_path, {"go": target}, max_array_items=3)
    assert len(decoder.decode("go").parameters["values"]) == 3  # type: ignore


def test_nested_result_is_valid_for_the_schema(tmp_path: Path) -> None:
    target = ("fn_tag", {"tags": ["x"], "point": {"x": 0.5, "y": 7}})
    result = _decoder(tmp_path, {"go": target}).decode("go")
    functions = [*make_functions(), *make_nested_functions()]
    assert validate_results(functions, [result.model_dump()]) == []


@pytest.mark.parametrize("seed", range(15))
def test_random_model_keeps_nested_output_valid(
    tmp_path: Path, seed: int
) -> None:
    path = make_vocab_file(tmp_path / "vocab.json")
    functions = make_nested_functions()
    decoder = ConstrainedDecoder(
        llm=FakeLLM(path, seed=seed),
        tokenizer=Tokenizer.from_files(path),
        functions=functions,
        max_string_tokens=8,
        max_array_items=4,
    )
    result = decoder.decode("whatever")
    assert validate_results(functions, [result.model_dump()]) == []


def test_model_helpers() -> None:
    nested = ParameterSpec.model_validate(
        {"type": "array", "items": {"type": "object", "properties": {
            "x": {"type": "number"}}}}
    )
    assert type_label(nested) == "array<object{x: number}>"
    assert is_supported(nested)
    assert default_value(nested) == []
    assert not is_supported(ParameterSpec(type="array"))
    assert not is_supported(ParameterSpec(type="null"))
    assert default_value(ParameterSpec(type="integer")) == 0


def test_prompts_describe_nested_types() -> None:
    functions = make_nested_functions()
    assert "array<number>" in build_selection_prompt("r", functions)
    long = build_arguments_prompt("r", functions[1])
    short = build_arguments_prompt("r", functions[1], compact=True)
    assert "object{x: number, y: integer}" in long
    assert len(short) < len(long)


# -- cache ------------------------------------------------------------------


def test_cache_avoids_model_calls_for_numbers_in_arrays(
    tmp_path: Path,
) -> None:
    target = ("fn_sum_list", {"values": [1.0, 2.0, 3.0]})
    cached = _decoder(tmp_path, {"go": target})
    cached.decode("go")
    uncached = _decoder(tmp_path, {"go": target}, logits_cache_size=0)
    uncached.decode("go")
    assert cached.cache_hits >= 3
    assert uncached.cache_hits == 0
    assert cached.llm_calls == uncached.llm_calls - cached.cache_hits


def test_cache_is_bounded(tmp_path: Path) -> None:
    decoder = _decoder(
        tmp_path,
        {"go": ("fn_sum_list", {"values": [1.0, 2.0, 3.0]})},
        logits_cache_size=2,
    )
    decoder.decode("go")
    assert len(decoder._cache) <= 2


# -- events and visualization -----------------------------------------------


def _events(tmp_path: Path, **options: Any) -> list[GenerationEvent]:
    events: list[GenerationEvent] = []
    target = ("fn_greet", {"name": "shrek"})
    decoder = _decoder(tmp_path, {"hi": target}, observer=events.append,
                       **options)
    decoder.decode("hi")
    return events


def test_events_follow_the_generation(tmp_path: Path) -> None:
    events = _events(tmp_path, top_k=3)
    kinds = [e.kind for e in events]
    assert kinds[0] == "start" and kinds[-1] == "result"
    assert {"prompt", "encode", "forced", "token"} <= set(kinds)
    encode = next(e for e in events if e.kind == "encode")
    assert encode.token_ids and len(encode.text) > 0
    token = next(e for e in events if e.kind == "token")
    assert 0 < token.allowed < token.vocab_size
    assert len(token.top) == 3
    typed = "".join(e.text for e in events if e.kind in ("forced", "token"))
    assert '"shrek' in typed


def test_encode_and_decode_integrate_with_constrained_decoding(
    tmp_path: Path,
) -> None:
    """Text -> ids (encode) -> chosen ids -> text (decode) is consistent."""
    path = make_vocab_file(tmp_path / "vocab.json")
    tokenizer = Tokenizer.from_files(path)
    events: list[GenerationEvent] = []
    decoder = ConstrainedDecoder(
        llm=FakeLLM(path, {"hi": ("fn_greet", {"name": "shrek"})}),
        tokenizer=tokenizer,
        functions=make_functions(),
        observer=events.append,
    )
    decoder.decode("hi")
    for event in events:
        if event.kind == "encode":
            assert tokenizer.decode(event.token_ids) == event.text
        if event.kind == "token":
            assert tokenizer.decode([event.token_id]) == event.text


def test_no_observer_means_no_events_needed(tmp_path: Path) -> None:
    decoder = _decoder(tmp_path, {"hi": ("fn_greet", {"name": "a"})})
    assert decoder.decode("hi").parameters == {"name": "a"}


def _render(mode: str, tmp_path: Path, **kwargs: Any) -> str:
    out = io.StringIO()
    viz = TerminalVisualizer(mode=mode, out=out, **kwargs)
    decoder = _decoder(
        tmp_path,
        {"hi": ("fn_greet", {"name": "shrek"})},
        observer=viz,
        top_k=2,
    )
    decoder.decode("hi")
    return out.getvalue()


def test_stream_mode_types_the_json(tmp_path: Path) -> None:
    text = _render("stream", tmp_path)
    assert json.loads(text) == {
        "prompt": "hi", "name": "fn_greet", "parameters": {"name": "shrek"},
    }


def test_stream_mode_waits_between_characters(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    sleeps: list[float] = []
    monkeypatch.setattr(time, "sleep", sleeps.append)
    text = _render("stream", tmp_path, delay=0.01)
    assert len(sleeps) == len(text) - 1  # every character but the newline
    assert set(sleeps) == {0.01}


def test_stream_mode_colors(tmp_path: Path) -> None:
    text = _render("stream", tmp_path, color=True)
    assert "\033[1;32m" in text and "\033[2m" in text


def test_trace_mode_shows_encode_constraint_and_decode(
    tmp_path: Path,
) -> None:
    text = _render("trace", tmp_path)
    assert "== request: hi" in text
    assert "encode" in text and "token(s)" in text
    assert "forced" in text and "no model call" in text
    assert "allowed" in text and "[model]" in text
    assert "raw top:" in text
    assert "=> " in text


def test_bad_visualizer_mode() -> None:
    with pytest.raises(ValueError):
        TerminalVisualizer(mode="nope")


# -- recovery ---------------------------------------------------------------


class Flaky(FakeLLM):
    """Fails with a RuntimeError for the first ``failures`` calls."""

    def __init__(self, *args: Any, failures: int, **kwargs: Any) -> None:
        super().__init__(*args, **kwargs)
        self.failures = failures

    def get_logits_from_input_ids(self, input_ids: list[int]) -> list[float]:
        if self.failures > 0:
            self.failures -= 1
            raise RuntimeError("out of memory")
        return super().get_logits_from_input_ids(input_ids)


def _flaky_decoder(tmp_path: Path, failures: int) -> ConstrainedDecoder:
    path = make_vocab_file(tmp_path / "vocab.json")
    model = Flaky(path, {"hi": ("fn_greet", {"name": "a"})}, failures=failures)
    return ConstrainedDecoder(
        llm=model,
        tokenizer=Tokenizer.from_files(path),
        functions=make_functions(),
    )


def test_transient_errors_are_retried(tmp_path: Path) -> None:
    notes: list[str] = []
    result = decode_with_recovery(
        _flaky_decoder(tmp_path, 2), "hi", retries=2, notes=notes
    )
    assert result.parameters == {"name": "a"}
    assert len(notes) == 2 and "retrying" in notes[0]


def test_retries_run_out(tmp_path: Path) -> None:
    with pytest.raises(RuntimeError):
        decode_with_recovery(_flaky_decoder(tmp_path, 5), "hi", retries=1)


def test_compact_prompt_is_tried_after_a_decoding_error(
    tmp_path: Path,
) -> None:
    decoder = _flaky_decoder(tmp_path, 0)
    seen: list[bool] = []
    real = decoder.decode

    def fake(request: str, *, compact: bool = False) -> FunctionCallResult:
        seen.append(compact)
        if not compact:
            raise DecodingError("boom")
        return real(request, compact=compact)

    object.__setattr__(decoder, "decode", fake)
    notes: list[str] = []
    result = decode_with_recovery(decoder, "hi", notes=notes)
    assert seen == [False, True]
    assert result.name == "fn_greet"
    assert "compact" in notes[0]


def test_compact_failure_is_reported(tmp_path: Path) -> None:
    decoder = _flaky_decoder(tmp_path, 0)

    def fail(request: str, *, compact: bool = False) -> FunctionCallResult:
        raise DecodingError("always")

    object.__setattr__(decoder, "decode", fail)
    with pytest.raises(DecodingError):
        decode_with_recovery(decoder, "hi")


# -- files, resume and the pipeline ----------------------------------------


FUNCTIONS = [
    {"name": "fn_greet", "parameters": {"name": {"type": "string"}}},
]


def _setup(tmp_path: Path, prompts: list[str]) -> tuple[Path, Path, Path]:
    functions = tmp_path / "functions.json"
    functions.write_text(json.dumps(FUNCTIONS))
    inputs = tmp_path / "prompts.json"
    inputs.write_text(json.dumps([{"prompt": p} for p in prompts]))
    return functions, inputs, tmp_path / "out" / "results.json"


def test_write_is_atomic(tmp_path: Path) -> None:
    path = tmp_path / "results.json"
    write_results(path, [FunctionCallResult(
        prompt="p", name="fn_greet", parameters={"name": "x"})])
    assert json.loads(path.read_text())[0]["name"] == "fn_greet"
    assert not list(tmp_path.glob("*.tmp"))


def test_load_existing_results(tmp_path: Path) -> None:
    path = tmp_path / "results.json"
    first = FunctionCallResult(prompt="a", name="fn_greet", parameters={})
    write_results(path, [first])
    assert load_existing_results(path, ["a", "b"]) == [first]
    assert load_existing_results(path, ["other"]) == []
    assert load_existing_results(tmp_path / "none.json", ["a"]) == []
    path.write_text("not json")
    assert load_existing_results(path, ["a"]) == []


def test_run_resume_and_duplicates(tmp_path: Path) -> None:
    functions, inputs, output = _setup(tmp_path, ["hi", "hi", "yo"])
    vocab = make_vocab_file(tmp_path / "vocab.json")
    targets: dict[str, Target] = {
        "hi": ("fn_greet", {"name": "a"}),
        "yo": ("fn_greet", {"name": "b"}),
    }
    assert run(functions, inputs, output, FakeLLM(vocab, targets)) == 0
    saved = json.loads(output.read_text())
    assert [r["parameters"] for r in saved] == [
        {"name": "a"}, {"name": "a"}, {"name": "b"}]

    # Resume: a model that fails when called proves nothing is recomputed.
    class Exploding(FakeLLM):
        def get_logits_from_input_ids(self, ids: list[int]) -> list[float]:
            raise AssertionError("model called")

    assert run(functions, inputs, output, Exploding(vocab),
               options=RunOptions(resume=True)) == 0
    assert json.loads(output.read_text()) == saved


def test_run_interrupt_saves_progress(tmp_path: Path) -> None:
    functions, inputs, output = _setup(tmp_path, ["hi", "yo"])
    vocab = make_vocab_file(tmp_path / "vocab.json")

    class Interrupt(FakeLLM):
        def get_logits_from_input_ids(self, ids: list[int]) -> list[float]:
            if b"yo" in b"".join(
                self._vocab.id_to_bytes[i] for i in ids
            ):
                raise KeyboardInterrupt
            return super().get_logits_from_input_ids(ids)

    model = Interrupt(vocab, {"hi": ("fn_greet", {"name": "a"})})
    assert run(functions, inputs, output, model) == 1
    assert [r["prompt"] for r in json.loads(output.read_text())] == ["hi"]


def test_run_with_visualization(tmp_path: Path) -> None:
    functions, inputs, output = _setup(tmp_path, ["hi"])
    vocab = make_vocab_file(tmp_path / "vocab.json")
    out = io.StringIO()
    code = run(
        functions, inputs, output,
        FakeLLM(vocab, {"hi": ("fn_greet", {"name": "a"})}),
        options=RunOptions(stream=True, out=out),
    )
    assert code == 0
    assert json.loads(out.getvalue())["name"] == "fn_greet"


def test_run_survives_a_failing_model(tmp_path: Path) -> None:
    functions, inputs, output = _setup(tmp_path, ["hi"])
    vocab = make_vocab_file(tmp_path / "vocab.json")
    model = Flaky(vocab, {}, failures=99)
    assert run(functions, inputs, output, model,
               options=RunOptions(retries=1)) == 1


# -- other models -----------------------------------------------------------


def test_sentencepiece_model_end_to_end(tmp_path: Path) -> None:
    path = make_sentencepiece_vocab_file(tmp_path / "sp.json")
    targets: dict[str, Target] = {
        "hi": ("fn_greet", {"name": "the 12"}),
    }
    model = FakeLLM(path, targets, size=3 + 256 + 7)
    decoder = ConstrainedDecoder(
        llm=model,
        tokenizer=Tokenizer.from_files(path),
        functions=make_functions(),
    )
    result = decoder.decode("hi")
    assert result.name == "fn_greet"
    assert result.parameters == {"name": "the 12"}


def test_model_name_is_passed_to_the_sdk(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    import sys
    import types

    from src.cli import load_model

    seen: list[Any] = []

    class Small_LLM_Model:  # noqa: N801 (name imposed by the SDK)
        def __init__(self, model_name: str = "default") -> None:
            seen.append(model_name)

    module = types.ModuleType("llm_sdk")
    module.Small_LLM_Model = Small_LLM_Model  # type: ignore[attr-defined]
    monkeypatch.setitem(sys.modules, "llm_sdk", module)
    load_model("other/model")
    load_model()
    assert seen == ["other/model", "default"]


def test_validate_nested_values() -> None:
    functions = make_nested_functions()
    good = {"prompt": "p", "name": "fn_tag",
            "parameters": {"tags": ["a"], "point": {"x": 1, "y": 2}}}
    assert validate_results(functions, [good]) == []
    bad = json.loads(json.dumps(good))
    bad["parameters"]["tags"] = ["a", 3]
    bad["parameters"]["point"] = {"x": 1}
    problems = validate_results(functions, [bad])
    assert len(problems) == 2 and "array<string>" in problems[0]
