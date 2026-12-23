"""Constrained decoding: turn a request into a schema-valid function call.

The answer is built piece by piece. Fixed pieces (keys, punctuation) are
queued as text and encoded, with our own tokenizer, just before the next
model call. Variable pieces (function name and argument values) are chosen
by the LLM, but only among the tokens that keep the output valid: the
logits of every other token are ignored (the same as setting them to
``-inf``) before the best remaining token is selected.

Cost control: the SDK recomputes the whole context for every token, so the
decoder tries to (1) make as few model calls as possible (a text shared by
all remaining candidates is forced, and forced pieces are encoded together),
(2) keep the context short (the arguments are extracted with a prompt that
only describes the chosen function) and (3) never ask twice for the same
context (a small LRU cache of logits).

Arguments may be nested: arrays and objects are generated recursively.
"""

import json
import re
from collections import OrderedDict
from typing import Any, Callable, Optional, Union

import numpy as np
import numpy.typing as npt
from pydantic import BaseModel, ConfigDict, Field, PrivateAttr

from .events import GenerationEvent, Observer
from .models import (
    FunctionCallResult,
    FunctionDefinition,
    ParameterSpec,
    ParamValue,
    default_value,
    is_supported,
)
from .prompts import (
    build_arguments_prompt,
    build_selection_prompt,
    is_regex_parameter,
)
from .tokenizer import Tokenizer
from .vocabulary import IntArray

FloatArray = npt.NDArray[np.float32]

_INTEGER_PREFIX = re.compile(r"^-?(?:0|[1-9][0-9]*)?$")
_INTEGER_FULL = re.compile(r"^-?(?:0|[1-9][0-9]*)$")
_NUMBER_PREFIX = re.compile(r"^-?(?:(?:0|[1-9][0-9]*)(?:\.[0-9]*)?)?$")
_NUMBER_FULL = re.compile(r"^-?(?:0|[1-9][0-9]*)(?:\.[0-9]+)?$")


class DecodingError(Exception):
    """Raised when no valid continuation can be generated."""


def regex_compiles(pattern: str) -> bool:
    """Tell whether a non-empty text is a valid Python regular expression."""
    if not pattern:
        return False
    try:
        re.compile(pattern)
    except (re.error, RecursionError, OverflowError, ValueError):
        return False
    return True


def repair_regex(pattern: str) -> str:
    """Close what a truncated regex left open (``[`` class, ``(`` group).

    Returns the repaired pattern when it compiles, otherwise the input.
    """
    closers: list[str] = []
    in_class = False
    escaped = False
    for char in pattern:
        if escaped:
            escaped = False
        elif char == "\\":
            escaped = True
        elif in_class:
            in_class = char != "]"
        elif char == "[":
            in_class = True
        elif char == "(":
            closers.append(")")
        elif char == ")" and closers:
            closers.pop()
    repaired = pattern[:-1] if escaped else pattern
    if in_class:
        repaired += "]"
    repaired += "".join(reversed(closers))
    return repaired if regex_compiles(repaired) else pattern


def _common_prefix(options: list[bytes]) -> bytes:
    """Longest common prefix of byte strings, cut on a character boundary."""
    first, last = min(options), max(options)
    size = 0
    while size < len(first) and first[size] == last[size]:
        size += 1
    return first[:size].decode("utf-8", errors="ignore").encode("utf-8")


class GenerationContext(BaseModel):
    """Token ids generated so far plus text waiting to be encoded.

    Attributes:
        pending: Text not encoded yet (the prompt, then forced pieces).
        ids: Token ids of the context.
    """

    pending: str = ""
    ids: list[int] = Field(default_factory=list)


class ConstrainedDecoder(BaseModel):
    """Generate function calls with schema-constrained decoding.

    Attributes:
        llm: The model; only ``get_logits_from_input_ids`` is used.
        tokenizer: Our tokenizer (``encode`` / ``decode``).
        functions: Functions the model may choose from.
        max_string_tokens: Safety cap on the length of string values.
        max_number_chars: Safety cap on the length of numbers.
        max_array_items: Safety cap on the length of arrays.
        logits_cache_size: Number of logits arrays kept (0 disables).
        observer: Optional callback receiving ``GenerationEvent`` objects.
        top_k: When an observer is set, how many best logits to report.
        skipped: Names of functions ignored (unsupported parameter type).
        llm_calls: Number of model calls made so far.
        cache_hits: Number of model calls avoided by the logits cache.
        warnings: Notes about the last ``decode`` call (default values used).
    """

    model_config = ConfigDict(arbitrary_types_allowed=True)

    llm: Any
    tokenizer: Tokenizer
    functions: list[FunctionDefinition]
    max_string_tokens: int = Field(default=128, gt=0)
    max_number_chars: int = Field(default=24, gt=0)
    max_array_items: int = Field(default=16, gt=0)
    logits_cache_size: int = Field(default=16, ge=0)
    observer: Optional[Observer] = None
    top_k: int = Field(default=0, ge=0)
    skipped: list[str] = Field(default_factory=list)
    llm_calls: int = 0
    cache_hits: int = 0
    warnings: list[str] = Field(default_factory=list)

    _available: dict[str, FunctionDefinition] = PrivateAttr(
        default_factory=dict
    )
    _cache: "OrderedDict[tuple[int, ...], FloatArray]" = PrivateAttr(
        default_factory=OrderedDict
    )
    _allowed: dict[tuple[tuple[str, ...], bytes], IntArray] = PrivateAttr(
        default_factory=dict
    )
    _stage: str = PrivateAttr(default="")
    _step: int = PrivateAttr(default=0)
    _was_cached: bool = PrivateAttr(default=False)

    def model_post_init(self, __context: Any) -> None:
        """Keep the functions that can be handled.

        Raises:
            DecodingError: If no function can be handled.
        """
        for function in self.functions:
            if all(is_supported(s) for s in function.parameters.values()):
                self._available[function.name] = function
            else:
                self.skipped.append(function.name)
        if not self._available:
            raise DecodingError("No usable function definition provided.")

    # -- events -----------------------------------------------------------

    def _emit(self, **fields: Any) -> None:
        if self.observer is not None:
            self.observer(GenerationEvent(stage=self._stage, **fields))

    def _force(self, ctx: GenerationContext, text: str) -> None:
        """Queue fixed text; it is encoded just before the next LLM call."""
        ctx.pending += text
        self._emit(kind="forced", text=text)

    def _new_context(self, stage: str, prompt: str) -> GenerationContext:
        self._stage = stage
        self._emit(kind="prompt", text=prompt)
        return GenerationContext(pending=prompt)

    # -- low level helpers ------------------------------------------------

    def _next_logits(self, ctx: GenerationContext) -> FloatArray:
        """Encode the pending text, then get the next logits (cached)."""
        if ctx.pending:
            new_ids = self.tokenizer.encode(ctx.pending)
            self._emit(kind="encode", text=ctx.pending, token_ids=new_ids)
            ctx.ids.extend(new_ids)
            ctx.pending = ""
        key = tuple(ctx.ids)
        cached = self._cache.get(key)
        self._step += 1
        if cached is not None:
            self._cache.move_to_end(key)
            self.cache_hits += 1
            self._was_cached = True
            return cached
        self._was_cached = False
        self.llm_calls += 1
        logits = np.asarray(
            self.llm.get_logits_from_input_ids(ctx.ids), dtype=np.float32
        )
        if self.logits_cache_size > 0:
            self._cache[key] = logits
            while len(self._cache) > self.logits_cache_size:
                self._cache.popitem(last=False)
        return logits

    @staticmethod
    def _best(logits: FloatArray, allowed: IntArray) -> tuple[int, float]:
        """Return the allowed token with the highest logit."""
        if allowed.size == 0:
            return -1, float("-inf")
        if int(allowed.max()) >= logits.shape[0]:
            allowed = allowed[allowed < logits.shape[0]]
            if allowed.size == 0:
                return -1, float("-inf")
        scores = logits[allowed]
        best = int(np.argmax(scores))
        return int(allowed[best]), float(scores[best])

    def _append(
        self,
        ctx: GenerationContext,
        token_id: int,
        logits: FloatArray,
        allowed: int,
    ) -> None:
        """Add a token chosen by the model to the context."""
        ctx.ids.append(token_id)
        if self.observer is None:
            return
        top: list[tuple[str, float]] = []
        if self.top_k > 0:
            count = min(self.top_k, logits.shape[0])
            best = np.argpartition(-logits, count - 1)[:count]
            best = best[np.argsort(-logits[best])]
            top = [
                (self.tokenizer.token_text(int(i)), float(logits[i]))
                for i in best
            ]
        self._emit(
            kind="token",
            text=self.tokenizer.decode([token_id]),
            token_id=token_id,
            allowed=allowed,
            vocab_size=int(logits.shape[0]),
            top=top,
            step=self._step,
            cached=self._was_cached,
        )

    # -- value generators -------------------------------------------------

    def _allowed_ids(
        self, candidates: list[str], remaining: list[bytes], chosen: bytes
    ) -> IntArray:
        """Tokens that continue at least one remaining candidate."""
        key = (tuple(candidates), chosen)
        memo = self._allowed.get(key)
        if memo is not None:
            return memo
        vocab = self.tokenizer.vocab
        allowed: set[int] = set()
        for option in remaining:
            rest = option[len(chosen):]
            longest = min(len(rest), vocab.max_token_len)
            for size in range(1, longest + 1):
                token_id = vocab.bytes_to_id.get(rest[:size])
                if token_id is not None:
                    allowed.add(token_id)
        result = np.fromiter(sorted(allowed), dtype=np.int64)
        if len(self._allowed) > 256:
            self._allowed.clear()
        self._allowed[key] = result
        return result

    def _choose_literal(
        self, ctx: GenerationContext, candidates: list[str]
    ) -> str:
        """Let the LLM pick one of the candidate texts.

        The model only decides where the candidates differ: any text shared
        by all the remaining candidates is forced without a model call.
        """
        options = [text.encode("utf-8") for text in candidates]
        chosen = b""
        while True:
            remaining = [o for o in options if o.startswith(chosen)]
            if not remaining:
                raise DecodingError("No candidate matches the chosen text.")
            common = _common_prefix(remaining)
            if len(common) > len(chosen):
                self._force(ctx, common[len(chosen):].decode("utf-8"))
                chosen = common
            if chosen in options:
                return chosen.decode("utf-8")
            allowed = self._allowed_ids(candidates, remaining, chosen)
            if allowed.size == 0:
                raise DecodingError("Vocabulary cannot spell a candidate.")
            logits = self._next_logits(ctx)
            token_id, _ = self._best(logits, allowed)
            if token_id < 0:
                raise DecodingError("No valid token for the logits size.")
            self._append(ctx, token_id, logits, int(allowed.size))
            chosen += self.tokenizer.vocab.id_to_bytes[token_id]

    def _generate_number(
        self, ctx: GenerationContext, integer: bool
    ) -> Union[int, float]:
        vocab = self.tokenizer.vocab
        prefix = _INTEGER_PREFIX if integer else _NUMBER_PREFIX
        full = _INTEGER_FULL if integer else _NUMBER_FULL
        text = ""
        while len(text) < self.max_number_chars:
            allowed = np.array(
                [
                    token_id
                    for token_id, piece in vocab.numeric_candidates
                    if prefix.match(text + piece)
                ],
                dtype=np.int64,
            )
            done = full.match(text) is not None
            if allowed.size == 0 and not done:
                raise DecodingError("Cannot continue the number.")
            logits = self._next_logits(ctx)
            best_id, best_score = self._best(logits, allowed)
            if done:
                _, stop_score = self._best(logits, vocab.terminator_ids)
                if best_id < 0 or stop_score > best_score:
                    break
            elif best_id < 0:
                raise DecodingError("No valid token for the logits size.")
            self._append(ctx, best_id, logits, int(allowed.size))
            text += vocab.id_to_bytes[best_id].decode("ascii")
        if text.endswith("."):
            text += "0"
        if full.match(text) is None:
            raise DecodingError(f"Generated an invalid number: {text!r}")
        return int(text) if integer else float(text)

    def _generate_string(
        self,
        ctx: GenerationContext,
        accept: Optional[Callable[[str], bool]] = None,
    ) -> str:
        """Generate raw text up to the closing quote.

        Args:
            ctx: Generation context.
            accept: Optional check run on the text before the string is
                allowed to end (used to keep regular expressions valid).
        """
        vocab = self.tokenizer.vocab
        content = bytearray()
        for _ in range(self.max_string_tokens):
            logits = self._next_logits(ctx)
            safe_id, safe_score = self._best(logits, vocab.string_safe_ids)
            end_id, end_score = self._best(logits, vocab.string_end_ids)
            can_end = end_id >= 0 and (safe_id < 0 or end_score >= safe_score)
            if can_end and accept is not None:
                closed = bytes(content) + vocab.string_end_prefix[end_id]
                can_end = accept(closed.decode("utf-8", errors="replace"))
            size = int(vocab.string_safe_ids.size + vocab.string_end_ids.size)
            if can_end:
                # The model chose to end the string. The token itself is
                # not kept (it may carry text after the quote): only its
                # text before the quote, then a forced closing quote.
                tail = vocab.string_end_prefix[end_id]
                if tail:
                    content += tail
                    self._force(ctx, tail.decode("utf-8", errors="replace"))
                break
            if safe_id < 0:
                break
            self._append(ctx, safe_id, logits, size)
            content += vocab.id_to_bytes[safe_id]
        return content.decode("utf-8", errors="replace")

    def _more_items(self, ctx: GenerationContext) -> bool:
        """Ask the model: another array item (``,``) or the end (``]``)?"""
        vocab = self.tokenizer.vocab
        logits = self._next_logits(ctx)
        _, comma = self._best(logits, vocab.comma_ids)
        _, close = self._best(logits, vocab.close_bracket_ids)
        return comma > close

    def _generate_array(
        self, ctx: GenerationContext, spec: ParameterSpec, regex: bool
    ) -> ParamValue:
        assert spec.items is not None
        items: list[ParamValue] = []
        self._force(ctx, "[")
        while True:
            items.append(self._generate_value(ctx, spec.items, regex))
            if len(items) >= self.max_array_items or not self._more_items(ctx):
                break
            self._force(ctx, ", ")
        self._force(ctx, "]")
        return items

    def _generate_object(
        self, ctx: GenerationContext, spec: ParameterSpec
    ) -> ParamValue:
        fields: dict[str, ParamValue] = {}
        self._force(ctx, "{")
        for index, (key, sub) in enumerate((spec.properties or {}).items()):
            separator = "" if index == 0 else ", "
            self._force(ctx, f"{separator}{json.dumps(key)}: ")
            fields[key] = self._generate_value(
                ctx, sub, is_regex_parameter(key)
            )
        self._force(ctx, "}")
        return fields

    def _generate_value(
        self, ctx: GenerationContext, spec: ParameterSpec, regex: bool = False
    ) -> ParamValue:
        kind = spec.type.lower()
        if kind == "string":
            self._force(ctx, '"')
            accept = regex_compiles if regex else None
            value = self._generate_string(ctx, accept=accept)
            if regex and not regex_compiles(value):
                value = repair_regex(value)
            self._force(ctx, '"')
            return value
        if kind == "number":
            return float(self._generate_number(ctx, integer=False))
        if kind == "integer":
            return self._generate_number(ctx, integer=True)
        if kind == "boolean":
            return self._choose_literal(ctx, ["true", "false"]) == "true"
        if kind == "array":
            return self._generate_array(ctx, spec, regex)
        if kind == "object":
            return self._generate_object(ctx, spec)
        raise DecodingError(f"Unsupported parameter type: {spec.type}")

    # -- the two steps of a function call ---------------------------------

    def _select_function(self, request: str, compact: bool) -> str:
        prompt = build_selection_prompt(
            request, list(self._available.values()), compact=compact
        )
        ctx = self._new_context("select", prompt)
        # The closing quote makes sure a name that is the beginning of
        # another one can still be told apart.
        quoted = self._choose_literal(
            ctx, [name + '"' for name in self._available]
        )
        return quoted[:-1]

    def _extract_arguments(
        self, request: str, function: FunctionDefinition, compact: bool
    ) -> dict[str, ParamValue]:
        parameters: dict[str, ParamValue] = {}
        if not function.parameters:
            return parameters
        prompt = build_arguments_prompt(request, function, compact=compact)
        ctx = self._new_context("args", prompt)
        for index, (key, spec) in enumerate(function.parameters.items()):
            separator = "" if index == 0 else ", "
            self._force(ctx, f"{separator}{json.dumps(key)}: ")
            try:
                parameters[key] = self._generate_value(
                    ctx, spec, is_regex_parameter(key)
                )
            except DecodingError as exc:
                default = default_value(spec)
                self.warnings.append(
                    f"parameter '{key}' set to {default!r} ({exc})"
                )
                parameters[key] = default
                self._force(ctx, json.dumps(default))
        return parameters

    # -- public API -------------------------------------------------------

    def decode(
        self, request: str, *, compact: bool = False
    ) -> FunctionCallResult:
        """Translate a natural-language request into a function call.

        A parameter that cannot be generated gets a default value of its
        type (and a note in ``warnings``) so that the result always
        matches the schema.

        Args:
            request: The user prompt.
            compact: Use the shortest prompts (no instructions, no
                examples); used by the error recovery.

        Returns:
            The chosen function name and its typed arguments.

        Raises:
            DecodingError: If the function itself cannot be selected.
        """
        self.warnings = []
        self._step = 0
        self._stage = ""
        self._emit(kind="start", text=request)
        name = self._select_function(request, compact)
        parameters = self._extract_arguments(
            request, self._available[name], compact
        )
        result = FunctionCallResult(
            prompt=request, name=name, parameters=parameters
        )
        self._emit(kind="result", result=result)
        return result
