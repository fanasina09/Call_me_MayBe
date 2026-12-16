"""Reading input files and writing the result file."""

import json
from pathlib import Path
from typing import Any, TypeVar

from pydantic import BaseModel, ValidationError

from .models import FunctionCallResult, FunctionDefinition, TestPrompt

ModelT = TypeVar("ModelT", bound=BaseModel)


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


def load_prompts(path: Path) -> list[TestPrompt]:
    """Load and validate the prompts file."""
    return _load_list(path, TestPrompt)


def write_results(path: Path, results: list[FunctionCallResult]) -> None:
    """Write the results as a JSON array, creating folders if needed."""
    try:
        path.parent.mkdir(parents=True, exist_ok=True)
        with open(path, "w", encoding="utf-8") as handle:
            json.dump(
                [result.model_dump() for result in results],
                handle,
                indent=2,
                ensure_ascii=False,
            )
            handle.write("\n")
    except OSError as exc:
        raise DataFileError(f"Cannot write '{path}': {exc}") from exc
