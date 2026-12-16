"""A fake language model used to test the decoder without llm_sdk."""

import json
from pathlib import Path
from typing import Optional

import numpy as np

from src.models import FunctionDefinition
from src.vocabulary import Vocabulary, bytes_to_unicode

EXTRA_TOKENS = ["fn_", "hello", '"}', '",', "12", "_numbers"]
MARKER = "Function call: "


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
    ]
    return [FunctionDefinition.model_validate(item) for item in raw]


class FakeTensor:
    """Mimics the shape and ``tolist`` of a 1 x n torch tensor."""

    def __init__(self, ids: list[int]) -> None:
        self._ids = ids

    def tolist(self) -> list[list[int]]:
        """Return the ids as a nested list."""
        return [list(self._ids)]


class FakeLLM:
    """Scripted ("oracle") or random model.

    In oracle mode the logits favour the next character of the JSON text
    registered for the request. In random mode they are pure noise, which
    checks that the decoder stays valid even with a useless model.
    """

    def __init__(
        self,
        vocab_path: Path,
        targets: Optional[dict[str, str]] = None,
        seed: Optional[int] = None,
    ) -> None:
        self._path = vocab_path
        self._vocab = Vocabulary.from_file(vocab_path)
        self._targets = targets or {}
        self._seed = seed
        self.size = 256 + len(EXTRA_TOKENS)

    def get_path_to_vocab_file(self) -> str:
        """Return the vocabulary path."""
        return str(self._path)

    def encode(self, text: str) -> FakeTensor:
        """Greedy longest-match tokenisation."""
        data = text.encode("utf-8")
        ids: list[int] = []
        pos = 0
        while pos < len(data):
            for size in range(self._vocab.max_token_len, 0, -1):
                token_id = self._vocab.bytes_to_id.get(data[pos:pos + size])
                if token_id is not None:
                    ids.append(token_id)
                    pos += size
                    break
        return FakeTensor(ids)

    def get_logits_from_input_ids(self, input_ids: list[int]) -> list[float]:
        """Return scripted or random logits."""
        if self._seed is not None:
            rng = np.random.default_rng(self._seed + len(input_ids))
            return [float(x) for x in rng.normal(size=self.size)]
        logits = [0.0] * self.size
        text = b"".join(
            self._vocab.id_to_bytes[i] for i in input_ids
        ).decode("utf-8", errors="replace")
        head, _, rest = text.rpartition(MARKER)
        request = head.rpartition("Request: ")[2].rstrip("\n")
        target = self._targets.get(request, "")
        if target.startswith(rest) and len(rest) < len(target):
            logits[ord(target[len(rest)])] = 10.0
        return logits
