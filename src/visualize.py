"""Visualization of the generation process in the terminal.

Two modes, fed by the ``GenerationEvent`` objects of the decoder:

* ``stream``: the JSON answer is typed live, like a chat assistant. Text
  forced by the constraint is dim, tokens chosen by the model are bold green.
* ``trace``: one line per step, showing how the tokenizer and the constraint
  work together: text -> ``encode`` -> ids -> constrained choice among
  ``allowed`` tokens -> ``decode`` -> text.
"""

import json
import sys
import time
from typing import Any

from pydantic import BaseModel, ConfigDict, Field

from .events import GenerationEvent

_DIM = "\033[2m"
_GREEN = "\033[1;32m"
_CYAN = "\033[36m"
_YELLOW = "\033[33m"
_RESET = "\033[0m"

MODES = ("stream", "trace")


class TerminalVisualizer(BaseModel):
    """Observer that prints the generation as it happens.

    Attributes:
        mode: ``stream`` or ``trace``.
        delay: Seconds to wait after each character (stream) or line
            (trace); 0 prints as fast as possible.
        color: Use ANSI colors.
        out: Where to write (default: standard output).
    """

    model_config = ConfigDict(arbitrary_types_allowed=True)

    mode: str = "stream"
    delay: float = Field(default=0.0, ge=0)
    color: bool = False
    out: Any = None
    _arguments_open: bool = False

    def model_post_init(self, __context: Any) -> None:
        """Check the mode and pick the default output."""
        if self.mode not in MODES:
            raise ValueError(f"mode must be one of {MODES}")
        if self.out is None:
            self.out = sys.stdout

    def __call__(self, event: GenerationEvent) -> None:
        """Handle one event."""
        if self.mode == "stream":
            self._stream(event)
        else:
            self._trace(event)

    # -- helpers ----------------------------------------------------------

    def _paint(self, text: str, style: str) -> str:
        return f"{style}{text}{_RESET}" if self.color else text

    def _type(self, text: str, style: str = "") -> None:
        """Write text one character at a time (the typewriter effect)."""
        for char in text:
            self.out.write(self._paint(char, style) if style else char)
            self.out.flush()
            if self.delay:
                time.sleep(self.delay)

    # -- stream mode ------------------------------------------------------

    def _open_arguments(self) -> None:
        if not self._arguments_open:
            self._arguments_open = True
            self._type(', "parameters": {', _DIM)

    def _stream(self, event: GenerationEvent) -> None:
        if event.kind == "start":
            self._arguments_open = False
            head = '{"prompt": ' + json.dumps(event.text) + ', "name": "'
            self._type(head, _DIM)
        elif event.kind in ("forced", "token"):
            if event.stage == "args":
                self._open_arguments()
            style = _GREEN if event.kind == "token" else _DIM
            self._type(event.text, style)
        elif event.kind == "result":
            self._open_arguments()
            self._type("}}", _DIM)
            self.out.write("\n")
            self.out.flush()

    # -- trace mode -------------------------------------------------------

    def _line(self, text: str) -> None:
        self.out.write(text + "\n")
        self.out.flush()
        if self.delay:
            time.sleep(self.delay)

    def _trace(self, event: GenerationEvent) -> None:
        stage = f"[{event.stage}]" if event.stage else ""
        if event.kind == "start":
            self._line(self._paint(f"== request: {event.text}", _CYAN))
        elif event.kind == "prompt":
            self._line(f"{stage} prompt built ({len(event.text)} chars)")
        elif event.kind == "encode":
            shown = event.text if len(event.text) <= 48 else (
                event.text[:45] + "..."
            )
            ids = event.token_ids
            ids_text = str(ids) if len(ids) <= 12 else (
                str(ids[:6])[:-1] + ", ..., " + str(ids[-3:])[1:]
            )
            self._line(
                f"  encode {shown!r} -> {len(ids)} token(s) {ids_text}"
            )
        elif event.kind == "forced":
            self._line(
                self._paint(f"  forced {event.text!r}", _DIM)
                + "  (no model call)"
            )
        elif event.kind == "token":
            share = 100.0 * event.allowed / max(event.vocab_size, 1)
            source = "cache" if event.cached else "model"
            head = (
                f"  step {event.step:>3} {event.text!r} id={event.token_id} "
                f"allowed {event.allowed}/{event.vocab_size} "
                f"({share:.2f}%) [{source}]"
            )
            self._line(self._paint(head, _GREEN))
            if event.top:
                best = ", ".join(
                    f"{text!r}={score:.1f}" for text, score in event.top
                )
                self._line(self._paint(f"           raw top: {best}", _YELLOW))
        elif event.kind == "result" and event.result is not None:
            data = json.dumps(event.result.model_dump(), ensure_ascii=False)
            self._line("  => " + data)
