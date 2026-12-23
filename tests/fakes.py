"""A fake language model used to test the decoder without llm_sdk."""

import json
from pathlib import Path
from typing import Any, Optional

import numpy as np

from src.models import FunctionDefinition
from src.prompts import ARGUMENTS_SUFFIX, SELECTION_SUFFIX
from src.vocabulary import Vocabulary, bytes_to_unicode

EXTRA_TOKENS = ["fn_", "hello", '"}', '",', "12", "_numbers"]

# What the oracle must produce for a request: (function name, arguments).
Target = tuple[str, dict[str, Any]]


def make_vocab_file(path: Path) -> Path:
    """Write a byte-level vocabulary (all bytes plus a few merges)."""
    mapping = bytes_to_unicode()
    token_to_id = {mapping[byte]: byte for byte in range(256)}
    for offset, text in enumerate(EXTRA_TOKENS):
        token = "".join(mapping[byte] for byte in text.encode("utf-8"))
        token_to_id[token] = 256 + offset
    with open(path, "w", encoding="utf-8") as handle:
        json.dump(token_to_id, handle)
    return path


def make_functions() -> list[FunctionDefinition]:
    """Return a small set of function definitions."""
    raw = [
        {
            "name": "fn_add_numbers",
            "description": "Add two numbers.",
            "parameters": {"a": {"type": "number"}, "b": {"type": "number"}},
        },
        {
            "name": "fn_greet",
            "description": "Greet a person.",
            "parameters": {"name": {"type": "string"}},
        },
        {
            "name": "fn_is_even",
            "description": "Tell if an integer is even.",
            "parameters": {"n": {"type": "integer"}},
        },
        {
            "name": "fn_flag",
            "description": "Set a flag.",
            "parameters": {"on": {"type": "boolean"}},
        },
        {
            "name": "fn_substitute_string_with_regex",
            "description": "Replace all matches of a regex in a string.",
            "parameters": {
                "source_string": {"type": "string"},
                "regex": {"type": "string"},
                "replacement": {"type": "string"},
            },
        },
    ]
    return [FunctionDefinition.model_validate(item) for item in raw]


def render_value(value: Any) -> str:
    """Write a value the way the decoder expects the model to."""
    if isinstance(value, bool):
        return "true" if value else "false"
    if isinstance(value, str):
        return f'"{value}"'
    if isinstance(value, list):
        return "[" + ", ".join(render_value(v) for v in value) + "]"
    if isinstance(value, dict):
        inner = ", ".join(
            f'"{k}": {render_value(v)}' for k, v in value.items()
        )
        return "{" + inner + "}"
    return repr(value)


def render_arguments(arguments: dict[str, Any]) -> str:
    """Write arguments the way the decoder expects the model to.

    Strings are raw text (no JSON escaping), as in the prompts.
    """
    parts = [f'"{key}": {render_value(v)}' for key, v in arguments.items()]
    return ", ".join(parts) + "}"


def make_nested_functions() -> list[FunctionDefinition]:
    """Functions with array and object parameters."""
    raw = [
        {
            "name": "fn_sum_list",
            "parameters": {
                "values": {"type": "array", "items": {"type": "number"}}
            },
        },
        {
            "name": "fn_tag",
            "parameters": {
                "tags": {"type": "array", "items": {"type": "string"}},
                "point": {
                    "type": "object",
                    "properties": {
                        "x": {"type": "number"},
                        "y": {"type": "integer"},
                    },
                },
            },
        },
        {
            "name": "fn_matrix",
            "parameters": {
                "rows": {
                    "type": "array",
                    "items": {
                        "type": "array",
                        "items": {"type": "integer"},
                    },
                }
            },
        },
    ]
    return [FunctionDefinition.model_validate(item) for item in raw]


class FakeLLM:
    """Scripted ("oracle") or random model.

    In oracle mode the logits favour the next byte of the text the model
    "should" write for the request: the function name during the selection
    step, the arguments during the extraction step. In random mode they are
    pure noise, which checks that the decoder stays valid even with a
    useless model. ``size`` can be lowered to simulate a broken model.
    """

    def __init__(
        self,
        vocab_path: Path,
        targets: Optional[dict[str, Target]] = None,
        seed: Optional[int] = None,
        size: Optional[int] = None,
    ) -> None:
        self._path = vocab_path
        self._vocab = Vocabulary.from_file(vocab_path)
        self._targets = targets or {}
        self._seed = seed
        self.size = size if size is not None else 256 + len(EXTRA_TOKENS)

    def get_path_to_vocab_file(self) -> str:
        """Return the vocabulary path."""
        return str(self._path)

    def get_logits_from_input_ids(self, input_ids: list[int]) -> list[float]:
        """Return scripted or random logits."""
        if self._seed is not None:
            rng = np.random.default_rng(self._seed + len(input_ids))
            return [float(x) for x in rng.normal(size=self.size)]
        logits = [0.0] * self.size
        data = b"".join(self._vocab.id_to_bytes[i] for i in input_ids)
        head, _, tail = data.rpartition(b"Request: ")
        request = tail.split(b"\n", 1)[0].decode("utf-8", errors="replace")
        after = tail.partition(b"\n")[2]
        if request not in self._targets:
            return logits
        name, arguments = self._targets[request]
        selection = SELECTION_SUFFIX.encode()
        extraction = ARGUMENTS_SUFFIX.encode()
        if after.startswith(selection):
            written = after[len(selection):]
            target = (name + '"').encode()
        elif after.startswith(extraction):
            written = after[len(extraction):]
            target = render_arguments(arguments).encode()
        else:
            return logits
        if target.startswith(written) and len(written) < len(target):
            position = self._vocab.bytes_to_id.get(
                bytes([target[len(written)]])
            )
            if position is not None and position < self.size:
                logits[position] = 10.0
        return logits


def make_sentencepiece_vocab_file(path: Path) -> Path:
    """Write a SentencePiece-style vocabulary (``<0xNN>`` + ``\u2581``)."""
    token_to_id: dict[str, int] = {"<unk>": 0, "<s>": 1, "</s>": 2}
    for byte in range(256):
        token_to_id[f"<0x{byte:02X}>"] = 3 + byte
    for text in ["fn_", "\u2581the", "hello", '"}', '",', "12", "\u2581a"]:
        token_to_id[text] = len(token_to_id)
    with open(path, "w", encoding="utf-8") as handle:
        json.dump(token_to_id, handle)
    return path
