"""Events emitted by the decoder, used to visualize the generation."""

from typing import Callable, Optional

from pydantic import BaseModel, Field

from .models import FunctionCallResult

# Kinds of events:
#   start    a request begins (``text`` is the request)
#   prompt   a prompt was built for a stage (``text`` is the prompt)
#   encode   text was encoded with our tokenizer (``text`` -> ``token_ids``)
#   forced   text added without any choice of the model
#   token    the model chose a token (decoded with our tokenizer)
#   result   the function call is complete (``result``)
KINDS = ("start", "prompt", "encode", "forced", "token", "result")


class GenerationEvent(BaseModel):
    """One step of the generation, as seen by an observer.

    Attributes:
        kind: See ``KINDS``.
        stage: ``select`` (function name) or ``args`` (arguments).
        text: Text concerned (forced text, token text, prompt...).
        token_id: Id of the chosen token (``token`` events).
        token_ids: Ids produced by an ``encode`` event.
        allowed: Number of tokens the constraint allowed at this step.
        vocab_size: Size of the vocabulary (to show how much was masked).
        top: Best tokens of the raw logits as ``(text, logit)`` pairs.
        step: Index of the model decision inside the request.
        cached: True when the logits came from the cache (no model call).
        result: The final call (``result`` events).
    """

    kind: str
    stage: str = ""
    text: str = ""
    token_id: int = -1
    token_ids: list[int] = Field(default_factory=list)
    allowed: int = 0
    vocab_size: int = 0
    top: list[tuple[str, float]] = Field(default_factory=list)
    step: int = 0
    cached: bool = False
    result: Optional[FunctionCallResult] = None


Observer = Callable[[GenerationEvent], None]
