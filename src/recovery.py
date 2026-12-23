"""Error recovery around the decoder.

Three levels, from the least to the most drastic:

1. a parameter that cannot be generated gets a default value of its type
   (done inside the decoder, reported in ``decoder.warnings``);
2. a transient failure of the model (out of memory, a runtime error) is
   retried a few times;
3. a request that cannot be decoded is retried with the *compact* prompts
   (shorter context, no examples) before it is given up.
"""

import time
from typing import Optional

from .decoder import ConstrainedDecoder, DecodingError
from .models import FunctionCallResult


def decode_with_recovery(
    decoder: ConstrainedDecoder,
    request: str,
    retries: int = 2,
    pause: float = 0.0,
    notes: Optional[list[str]] = None,
) -> FunctionCallResult:
    """Decode a request, recovering from failures when possible.

    Args:
        decoder: The decoder to use.
        request: The user prompt.
        retries: Retries after a transient model failure.
        pause: Seconds to wait before a retry.
        notes: Receives a line for each recovery action taken.

    Returns:
        The function call.

    Raises:
        DecodingError: If even the compact prompts fail.
        Exception: The last transient error when the retries ran out.
    """
    log = notes if notes is not None else []
    compact = False
    attempts_left = retries
    while True:
        try:
            return decoder.decode(request, compact=compact)
        except DecodingError as exc:
            if compact:
                raise
            log.append(
                f"decoding failed ({exc}); retrying with compact prompts"
            )
            compact = True
        except KeyboardInterrupt:
            raise
        except Exception as exc:  # the model may fail in any way
            if attempts_left <= 0:
                raise
            attempts_left -= 1
            log.append(f"model error ({exc}); retrying")
            if pause:
                time.sleep(pause)
