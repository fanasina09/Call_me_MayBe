"""Compare our tokenizer with the SDK's ``encode`` / ``decode``.

This is a check tool, not part of the program: the SDK's ``encode`` is
used here only as the reference to compare with. Run it with
``make compare-tokenizer`` (needs the model to be downloaded).
"""

import argparse
import sys
from typing import Any, Optional, Sequence

from src.cli import load_model
from src.tokenizer import Tokenizer

SAMPLES = [
    "What is the sum of 2 and 3?",
    "Greet shrek",
    "Replace all numbers in \"Hello 34 I'm 233 years old\" with NUMBERS",
    "Reverse the string 'hello'",
    r"regex \d+ and [aeiouAEIOU]",
    '{"name": "fn_add_numbers", "parameters": {"a": 265, "b": 3.5}}',
    "Accents: é à ü, emoji 😀, tabs\tand\nnewlines",
    "   leading and trailing   ",
]


def _flat(encoded: Any) -> list[int]:
    if hasattr(encoded, "tolist"):
        encoded = encoded.tolist()
    while encoded and isinstance(encoded[0], list):
        encoded = encoded[0]
    return [int(i) for i in encoded]


def main(argv: Optional[Sequence[str]] = None) -> int:
    """Print the differences; return 1 if any text differs."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model", default=None)
    args = parser.parse_args(argv)
    model = load_model(args.model)
    ours = Tokenizer.from_model(model)
    different = 0
    for text in SAMPLES:
        mine = ours.encode(text)
        reference = _flat(model.encode(text))
        same = mine == reference
        round_trip = ours.decode(mine) == text
        print(f"{'OK ' if same and round_trip else 'DIFF'} {text!r}")
        if not same:
            different += 1
            print(f"   ours : {mine}\n   sdk  : {reference}")
        if not round_trip:
            print(f"   decode(encode(text)) = {ours.decode(mine)!r}")
    print(f"{len(SAMPLES) - different}/{len(SAMPLES)} identical to the SDK")
    return 1 if different else 0


if __name__ == "__main__":
    sys.exit(main())
