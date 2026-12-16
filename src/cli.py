"""Command line interface and processing pipeline."""

import argparse
import importlib
import os
import sys
from pathlib import Path
from typing import Any, Optional, Sequence

from .decoder import ConstrainedDecoder, DecodingError, LanguageModel
from .files import (
    DataFileError,
    load_functions,
    load_prompts,
    write_results,
)
from .models import FunctionCallResult
from .vocabulary import Vocabulary, VocabularyError

DEFAULT_FUNCTIONS = Path("data/input/functions_definition.json")
DEFAULT_INPUT = Path("data/input/function_calling_tests.json")
DEFAULT_OUTPUT = Path("data/output/function_calling_results.json")


class ModelLoadError(Exception):
    """Raised when the LLM cannot be loaded."""


def parse_args(argv: Optional[Sequence[str]] = None) -> argparse.Namespace:
    """Parse command line arguments."""
    parser = argparse.ArgumentParser(
        prog="python -m src",
        description="Translate natural-language prompts into function "
        "calls using constrained decoding.",
    )
    parser.add_argument(
        "--functions_definition",
        type=Path,
        default=DEFAULT_FUNCTIONS,
        help=f"functions definition file (default: {DEFAULT_FUNCTIONS})",
    )
    parser.add_argument(
        "--input",
        type=Path,
        default=DEFAULT_INPUT,
        help=f"prompts file (default: {DEFAULT_INPUT})",
    )
    parser.add_argument(
        "--output",
        type=Path,
        default=DEFAULT_OUTPUT,
        help=f"result file (default: {DEFAULT_OUTPUT})",
    )
    parser.add_argument(
        "--model_dir",
        type=Path,
        default=None,
        help="folder where the LLM is downloaded/cached (sets HF_HOME; "
        "default: Hugging Face default cache)",
    )
    return parser.parse_args(argv)


def load_model() -> LanguageModel:
    """Instantiate the provided ``llm_sdk`` model (Qwen3-0.6B).

    Raises:
        ModelLoadError: If the SDK is missing or the model fails to load.
    """
    model_class: Any = None
    last_error: Optional[ImportError] = None
    # "llm_sdk" when installed by uv; "llm_sdk.llm_sdk" when ./llm_sdk is
    # only visible as a plain folder on the import path.
    for module_name in ("llm_sdk", "llm_sdk.llm_sdk"):
        try:
            module = importlib.import_module(module_name)
        except ImportError as exc:
            last_error = exc
            continue
        model_class = getattr(module, "Small_LLM_Model", None)
        if model_class is not None:
            break
    if model_class is None:
        raise ModelLoadError(
            "Cannot import Small_LLM_Model from 'llm_sdk'. Keep the "
            "llm_sdk folder next to src/ and run 'uv sync' "
            f"({last_error})."
        )
    try:
        model: LanguageModel = model_class()
    except Exception as exc:  # the SDK may raise anything while loading
        raise ModelLoadError(f"Cannot load the model: {exc}") from exc
    return model


def run(
    functions_path: Path,
    input_path: Path,
    output_path: Path,
    model: Optional[LanguageModel] = None,
) -> int:
    """Process every prompt and write the result file.

    Args:
        functions_path: Functions definition JSON file.
        input_path: Prompts JSON file.
        output_path: Where the results are written.
        model: Language model to use (loaded from llm_sdk when None).

    Returns:
        0 when every prompt was processed, 1 otherwise.
    """
    functions = load_functions(functions_path)
    prompts = load_prompts(input_path)
    if model is None:
        model = load_model()
    vocab = Vocabulary.from_file(model.get_path_to_vocab_file())
    decoder = ConstrainedDecoder(model, vocab, functions)
    for name in decoder.skipped:
        print(
            f"Warning: '{name}' ignored (unsupported parameter type).",
            file=sys.stderr,
        )
    results: list[FunctionCallResult] = []
    failures = 0
    for number, item in enumerate(prompts, start=1):
        try:
            results.append(decoder.decode(item.prompt))
            print(f"[{number}/{len(prompts)}] {results[-1].name}")
        except DecodingError as exc:
            failures += 1
            print(
                f"[{number}/{len(prompts)}] skipped ({exc})",
                file=sys.stderr,
            )
    write_results(output_path, results)
    print(f"{len(results)} result(s) written to {output_path}")
    return 0 if failures == 0 else 1


def main(argv: Optional[Sequence[str]] = None) -> int:
    """Program entry point; never lets an exception escape."""
    args = parse_args(argv)
    if args.model_dir is not None:
        # Must be set before llm_sdk (huggingface_hub) is imported.
        os.environ["HF_HOME"] = str(args.model_dir.expanduser().resolve())
    try:
        return run(args.functions_definition, args.input, args.output)
    except (DataFileError, VocabularyError, ModelLoadError) as exc:
        print(f"Error: {exc}", file=sys.stderr)
    except KeyboardInterrupt:
        print("Interrupted.", file=sys.stderr)
    except Exception as exc:  # last safety net: report, do not crash
        print(f"Unexpected error: {exc}", file=sys.stderr)
    return 1
