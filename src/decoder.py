"""Constrained decoding: turn a request into a schema-valid function call.

The JSON answer is built piece by piece. Fixed pieces (keys, punctuation)
are appended directly to the token ids. Variable pieces (function name and
argument values) are chosen by the LLM, but only among the tokens that keep
the output valid: the logits of every other token are ignored (the same as
setting them to ``-inf``) before the best remaining token is selected.
"""

import json
import re
from typing import Any, Protocol

import numpy as np
import numpy.typing as npt

from .models import FunctionCallResult, FunctionDefinition, ParamValue
from .vocabulary import IntArray, Vocabulary

SUPPORTED_TYPES = frozenset({"number", "integer", "string", "boolean"})

_INTEGER_PREFIX = re.compile(r"^-?(?:0|[1-9][0-9]*)?$")
_INTEGER_FULL = re.compile(r"^-?(?:0|[1-9][0-9]*)$")
_NUMBER_PREFIX = re.compile(r"^-?(?:(?:0|[1-9][0-9]*)(?:\.[0-9]*)?)?$")
_NUMBER_FULL = re.compile(r"^-?(?:0|[1-9][0-9]*)(?:\.[0-9]+)?$")


class DecodingError(Exception):
    """Raised when no valid continuation can be generated."""


class LanguageModel(Protocol):
    """The part of ``llm_sdk.Small_LLM_Model`` used by the decoder."""

    def get_logits_from_input_ids(
        self, input_ids: list[int]
    ) -> list[float]:
        """Return the next-token logits for the given token ids."""

    def get_path_to_vocab_file(self) -> str:
        """Return the path of the vocabulary JSON file."""

    def encode(self, text: str) -> Any:
        """Encode text into token ids (list or tensor)."""


def _flatten(obj: Any, out: list[int]) -> None:
    if isinstance(obj, (list, tuple)):
        for item in obj:
            _flatten(item, out)
    else:
        out.append(int(obj))


def to_id_list(encoded: Any) -> list[int]:
    """Convert an encoder result (list or tensor, 1-D or 2-D) to ids."""
    if hasattr(encoded, "tolist"):
        encoded = encoded.tolist()
    flat: list[int] = []
    _flatten(encoded, flat)
    return flat


def build_prompt(request: str, functions: list[FunctionDefinition]) -> str:
    """Build the text the model continues from.

    The text ends right after ``{"name": "`` so that the model only has to
    pick the function name next.
    """
    lines = []
    for function in functions:
        params = ", ".join(
            f"{name}: {spec.type}"
            for name, spec in function.parameters.items()
        )
        lines.append(f"- {function.name}({params}): {function.description}")
    catalog = "\n".join(lines)
    return (
        "You are a function calling assistant. Choose the single best "
        "function for the user request and extract its arguments exactly "
        "as they appear in the request. Reply with one JSON object.\n\n"
        f"Available functions:\n{catalog}\n\n"
        f"Request: {request}\n"
        'Function call: {"name": "'
    )


class _Context:
    """Token ids generated so far plus text waiting to be encoded."""

    def __init__(self, prompt: str) -> None:
        self.ids: list[int] = []
        self.pending = prompt

    def force(self, text: str) -> None:
        """Queue fixed text; it is encoded just before the next LLM call."""
        self.pending += text


class ConstrainedDecoder:
    """Generate function calls with schema-constrained decoding."""

    def __init__(
        self,
        model: LanguageModel,
        vocab: Vocabulary,
        functions: list[FunctionDefinition],
        max_string_tokens: int = 128,
        max_number_chars: int = 24,
    ) -> None:
        """Create a decoder.

        Args:
            model: The language model (logits provider and encoder).
            vocab: Vocabulary matching the model.
            functions: Functions the model may choose from.
            max_string_tokens: Safety cap on the length of string values.
            max_number_chars: Safety cap on the length of numbers.

        Raises:
            DecodingError: If no function can be handled.
        """
        self._model = model
        self._vocab = vocab
        self._max_string_tokens = max_string_tokens
        self._max_number_chars = max_number_chars
        self.skipped: list[str] = []
        self._functions: dict[str, FunctionDefinition] = {}
        for function in functions:
            types = {
                spec.type.lower() for spec in function.parameters.values()
            }
            if types <= SUPPORTED_TYPES:
                self._functions[function.name] = function
            else:
                self.skipped.append(function.name)
        if not self._functions:
            raise DecodingError("No usable function definition provided.")

    # -- low level helpers -------------------------------------------------

    def _next_logits(self, ctx: _Context) -> npt.NDArray[np.float64]:
        if ctx.pending:
            ctx.ids.extend(to_id_list(self._model.encode(ctx.pending)))
            ctx.pending = ""
        raw = self._model.get_logits_from_input_ids(ctx.ids)
        return np.asarray(raw, dtype=np.float64)

    @staticmethod
    def _best(
        logits: npt.NDArray[np.float64], allowed: IntArray
    ) -> tuple[int, float]:
        """Return the allowed token with the highest logit."""
        valid = allowed[allowed < logits.shape[0]]
        if valid.size == 0:
            return -1, float("-inf")
        scores = logits[valid]
        best = int(np.argmax(scores))
        return int(valid[best]), float(scores[best])

    # -- value generators --------------------------------------------------

    def _choose_literal(self, ctx: _Context, candidates: list[str]) -> str:
        """Let the LLM pick one of the candidate texts, token by token."""
        options = [text.encode("utf-8") for text in candidates]
        chosen = b""
        while chosen not in options:
            remaining = [o for o in options if o.startswith(chosen)]
            if len(remaining) == 1:
                # Only one possible text left: nothing to decide, so the
                # rest is forced without paying for LLM calls.
                tail = remaining[0][len(chosen):].decode("utf-8")
                ctx.force(tail)
                return (chosen + remaining[0][len(chosen):]).decode("utf-8")
            allowed: set[int] = set()
            for option in options:
                if not option.startswith(chosen):
                    continue
                rest = option[len(chosen):]
                longest = min(len(rest), self._vocab.max_token_len)
                for size in range(1, longest + 1):
                    token_id = self._vocab.bytes_to_id.get(rest[:size])
                    if token_id is not None:
                        allowed.add(token_id)
            if not allowed:
                raise DecodingError("Vocabulary cannot spell a candidate.")
            logits = self._next_logits(ctx)
            token_id, _ = self._best(
                logits, np.fromiter(allowed, dtype=np.int64)
            )
            if token_id < 0:
                raise DecodingError("No valid token for the logits size.")
            ctx.ids.append(token_id)
            chosen += self._vocab.id_to_bytes[token_id]
        return chosen.decode("utf-8")

    def _generate_number(
        self, ctx: _Context, integer: bool
    ) -> ParamValue:
        prefix = _INTEGER_PREFIX if integer else _NUMBER_PREFIX
        full = _INTEGER_FULL if integer else _NUMBER_FULL
        candidates = [
            (token_id, text)
            for token_id in self._vocab.numeric_ids.tolist()
            if (text := self._vocab.text_of(token_id)) is not None
        ]
        text = ""
        while len(text) < self._max_number_chars:
            allowed = [
                token_id for token_id, piece in candidates
                if prefix.match(text + piece)
            ]
            done = full.match(text) is not None
            if not allowed and not done:
                raise DecodingError("Cannot continue the number.")
            logits = self._next_logits(ctx)
            best_id, best_score = self._best(
                logits, np.array(allowed, dtype=np.int64)
            )
            if done:
                _, stop_score = self._best(logits, self._vocab.terminator_ids)
                if best_id < 0 or stop_score > best_score:
                    break
            ctx.ids.append(best_id)
            text += self._vocab.id_to_bytes[best_id].decode("ascii")
        if text.endswith("."):
            text += "0"
        if full.match(text) is None:
            raise DecodingError(f"Generated an invalid number: {text!r}")
        return int(text) if integer else float(text)

    def _generate_string(self, ctx: _Context) -> str:
        content = bytearray()
        for _ in range(self._max_string_tokens):
            logits = self._next_logits(ctx)
            safe_id, safe_score = self._best(
                logits, self._vocab.string_safe_ids
            )
            end_id, end_score = self._best(
                logits, self._vocab.string_end_ids
            )
            if end_id >= 0 and (safe_id < 0 or end_score >= safe_score):
                content += self._vocab.string_end_prefix[end_id]
                break
            if safe_id < 0:
                break
            ctx.ids.append(safe_id)
            content += self._vocab.id_to_bytes[safe_id]
        return content.decode("utf-8", errors="replace")

    def _generate_value(self, ctx: _Context, type_name: str) -> ParamValue:
        kind = type_name.lower()
        if kind == "string":
            ctx.force('"')
            value = self._generate_string(ctx)
            ctx.force('"')
            return value
        if kind == "number":
            return float(self._generate_number(ctx, integer=False))
        if kind == "integer":
            return self._generate_number(ctx, integer=True)
        if kind == "boolean":
            return self._choose_literal(ctx, ["true", "false"]) == "true"
        raise DecodingError(f"Unsupported parameter type: {type_name}")

    # -- public API --------------------------------------------------------

    def decode(self, request: str) -> FunctionCallResult:
        """Translate a natural-language request into a function call.

        Args:
            request: The user prompt.

        Returns:
            The chosen function name and its typed arguments.

        Raises:
            DecodingError: If generation cannot be completed.
        """
        ctx = _Context(build_prompt(request, list(self._functions.values())))
        quoted = self._choose_literal(
            ctx, [name + '"' for name in self._functions]
        )
        name = quoted[:-1]
        function = self._functions[name]
        ctx.force(', "parameters": {')
        parameters: dict[str, ParamValue] = {}
        for index, (key, spec) in enumerate(function.parameters.items()):
            separator = "" if index == 0 else ", "
            ctx.force(f"{separator}{json.dumps(key)}: ")
            parameters[key] = self._generate_value(ctx, spec.type)
        return FunctionCallResult(
            prompt=request, name=name, parameters=parameters
        )
