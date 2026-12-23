"""Reading input files and writing the result file."""

import json
import os
from pathlib import Path
from typing import Any, TypeVar

from pydantic import BaseModel, ValidationError

from .models import FunctionCallResult, FunctionDefinition, TestPrompt

ModelT = TypeVar("ModelT", bound=BaseModel)

DEFAULT_FUNCTIONS = Path("data/input/functions_definition.json")
DEFAULT_INPUT = Path("data/input/function_calling_tests.json")
DEFAULT_OUTPUT = Path("data/output/function_calling_results.json")


class DataFileError(Exception):
    """Raised when an input or output file cannot be handled."""


def _load_json(path: Path) -> Any:
    try:
        with open(path, encoding="utf-8") as handle:
            return json.load(handle)
    except FileNotFoundError as exc:
        raise DataFileError(f"File not found: '{path}'") from exc
    except IsADirectoryError as exc:
        raise DataFileError(f"'{path}' is a directory, not a file") from exc
    except json.JSONDecodeError as exc:
        raise DataFileError(
            f"Invalid JSON in '{path}' (line {exc.lineno}, "
            f"column {exc.colno}): {exc.msg}"
        ) from exc
    except (OSError, UnicodeDecodeError) as exc:
        raise DataFileError(f"Cannot read '{path}': {exc}") from exc


def _load_list(path: Path, model: type[ModelT]) -> list[ModelT]:
    data = _load_json(path)
    if not isinstance(data, list):
        raise DataFileError(f"'{path}' must contain a JSON array.")
    items: list[ModelT] = []
    for index, entry in enumerate(data):
        try:
            items.append(model.model_validate(entry))
        except ValidationError as exc:
            first = exc.errors()[0]
            where = ".".join(str(part) for part in first["loc"])
            raise DataFileError(
                f"Invalid entry #{index} in '{path}' "
                f"({where or 'entry'}): {first['msg']}"
            ) from exc
    return items


def load_functions(path: Path) -> list[FunctionDefinition]:
    """Load and validate the functions definition file."""
    functions = _load_list(path, FunctionDefinition)
    if not functions:
        raise DataFileError(f"'{path}' does not define any function.")
    return functions


def load_results(path: Path) -> list[Any]:
    """Load a result file as plain JSON data (to be validated)."""
    data = _load_json(path)
    if not isinstance(data, list):
        raise DataFileError(f"'{path}' must contain a JSON array.")
    return list(data)


def load_prompts(path: Path) -> list[TestPrompt]:
    """Load and validate the prompts file.

    Raises:
        DataFileError: If the file has no prompt, or an empty prompt.
    """
    prompts = _load_list(path, TestPrompt)
    if not prompts:
        raise DataFileError(f"'{path}' does not contain any prompt.")
    for index, item in enumerate(prompts):
        if not item.prompt.strip():
            raise DataFileError(
                f"Invalid entry #{index} in '{path}': the prompt is empty."
            )
    return prompts


def write_results(path: Path, results: list[FunctionCallResult]) -> None:
    """Write the results as a JSON array, creating folders if needed.

    The file is written under a temporary name then renamed, so a crash or
    an interruption never leaves a half-written result file.
    """
    temporary = path.with_name(path.name + ".tmp")
    try:
        path.parent.mkdir(parents=True, exist_ok=True)
        with open(temporary, "w", encoding="utf-8") as handle:
            json.dump(
                [result.model_dump() for result in results],
                handle,
                indent=2,
                ensure_ascii=False,
            )
            handle.write("\n")
        os.replace(temporary, path)
    except OSError as exc:
        raise DataFileError(f"Cannot write '{path}': {exc}") from exc


def load_existing_results(
    path: Path, prompts: list[str]
) -> list[FunctionCallResult]:
    """Results already saved for the first prompts (for ``--resume``).

    Stops at the first entry that is invalid or does not match the prompt
    at the same position. A missing or unreadable file gives an empty list.
    """
    try:
        data = _load_json(path)
    except DataFileError:
        return []
    done: list[FunctionCallResult] = []
    if not isinstance(data, list):
        return done
    for entry, prompt in zip(data, prompts):
        try:
            result = FunctionCallResult.model_validate(entry)
        except ValidationError:
            break
        if result.prompt != prompt:
            break
        done.append(result)
    return done
