"""Prompt templates sent to the language model.

The work is split in two short prompts instead of one long one, because the
SDK recomputes the whole context for every generated token:

1. *selection*: the catalog of functions and the request; the model only
   has to write the name of the function (one or two model calls).
2. *arguments*: only the chosen function (no catalog) and one tiny example
   built from the parameter types of that function.

String values are written as raw text (no JSON escaping): the result file
is escaped later by ``json``. The examples follow the same convention.

A *compact* variant without instructions or examples is used when the
normal prompt failed (see ``recovery.py``).
"""

import re

from .models import FunctionDefinition, type_label

_REGEX_NAME = re.compile(r"regex|regexp|pattern", re.IGNORECASE)

SELECTION_SUFFIX = 'Function name: "'
ARGUMENTS_SUFFIX = "Arguments: {"

_RULES = (
    "Extract the arguments of the function call from the request. "
    "Copy values exactly. Strings are raw text between double quotes; "
    "numbers and booleans have no quotes.\n\n"
)

# type -> (parameter declaration, words in the request, JSON written)
_TYPE_EXAMPLES = {
    "string": ("word: string", "the word 'hello'", '"word": "hello"'),
    "integer": ("times: integer", "3 times", '"times": 3'),
    "number": ("ratio: number", "ratio 0.5", '"ratio": 0.5'),
    "boolean": ("loud: boolean", "loud", '"loud": true'),
    "array": (
        "tags: array<string>",
        "tags red and blue",
        '"tags": ["red", "blue"]',
    ),
    "object": (
        "point: object{x: number, y: number}",
        "point x 1 y 2",
        '"point": {"x": 1, "y": 2}',
    ),
}

# Regular expressions are written as raw Python re syntax.
_REGEX_EXAMPLES = (
    "Function: fn_replace(text: string, pattern: string, repl: string)\n"
    "Request: Replace all digits in 'a1b22' with '#'\n"
    'Arguments: {"text": "a1b22", "pattern": "\\d+", "repl": "#"}\n'
    "Request: Replace every vowel in 'Banana' with '*'\n"
    'Arguments: {"text": "Banana", "pattern": "[aeiouAEIOU]", '
    '"repl": "*"}\n'
    "Request: Replace the word 'cat' with 'dog' in 'The cat sat'\n"
    'Arguments: {"text": "The cat sat", "pattern": "cat", '
    '"repl": "dog"}\n\n'
)


def is_regex_parameter(name: str) -> bool:
    """Tell whether a parameter name designates a regular expression."""
    return _REGEX_NAME.search(name) is not None


def signature(function: FunctionDefinition) -> str:
    """Return ``name(param: type, ...)`` for a function."""
    params = ", ".join(
        f"{name}: {type_label(spec)}"
        for name, spec in function.parameters.items()
    )
    return f"{function.name}({params})"


def _type_example(types: set[str]) -> str:
    """Build a one-line example that only shows the given types."""
    chosen = [t for t in _TYPE_EXAMPLES if t in types]
    if not chosen:
        return ""
    declarations = ", ".join(_TYPE_EXAMPLES[t][0] for t in chosen)
    words = " and ".join(_TYPE_EXAMPLES[t][1] for t in chosen)
    written = ", ".join(_TYPE_EXAMPLES[t][2] for t in chosen)
    return (
        f"Function: fn_example({declarations})\n"
        f"Request: Use {words}\n"
        f"Arguments: {{{written}}}\n\n"
    )


def build_selection_prompt(
    request: str,
    functions: list[FunctionDefinition],
    compact: bool = False,
) -> str:
    """Build the prompt used to pick the function.

    The text ends right after an opening double quote, so the model only
    has to write the function name next.
    """
    catalog = "\n".join(
        f"- {signature(function)}: {function.description}"
        for function in functions
    )
    instruction = (
        "" if compact
        else "Choose the function that best matches the user request.\n\n"
    )
    return (
        f"{instruction}Functions:\n{catalog}\n\n"
        f"Request: {request}\n"
        f"{SELECTION_SUFFIX}"
    )


def build_arguments_prompt(
    request: str, function: FunctionDefinition, compact: bool = False
) -> str:
    """Build the prompt used to extract the arguments of one function.

    The text ends right after ``{``: the decoder writes the keys itself.
    """
    parts: list[str] = []
    if not compact:
        types = {spec.type.lower() for spec in function.parameters.values()}
        parts.append(_RULES)
        if any(is_regex_parameter(name) for name in function.parameters):
            # The regex examples already show strings: add the others.
            parts.append(_REGEX_EXAMPLES)
            parts.append(_type_example(types - {"string"}))
        else:
            parts.append(_type_example(types))
    parts.append(
        f"Function: {signature(function)}\n"
        f"Description: {function.description}\n"
        f"Request: {request}\n"
        f"{ARGUMENTS_SUFFIX}"
    )
    return "".join(parts)
