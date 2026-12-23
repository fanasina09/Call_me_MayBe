"""Command line interface and processing pipeline."""

import argparse
import importlib
import os
import sys
import time
from pathlib import Path
from typing import Any, Optional, Sequence

from pydantic import BaseModel, ConfigDict, Field

from .decoder import ConstrainedDecoder, DecodingError
from .files import (
    DEFAULT_FUNCTIONS,
    DEFAULT_INPUT,
    DEFAULT_OUTPUT,
    DataFileError,
    load_existing_results,
    load_functions,
    load_prompts,
    write_results,
)
from .models import FunctionCallResult
from .recovery import decode_with_recovery
from .tokenizer import Tokenizer
from .validate import validate_results
from .visualize import TerminalVisualizer
from .vocabulary import VocabularyError

DEFAULT_MODEL = "Qwen/Qwen3-0.6B"


class RunOptions(BaseModel):
    """Options of a run that do not concern the files.

    Attributes:
        stream: Type the JSON answers live, like a chat assistant.
        trace: Show every step (encode, constraint, decode).
        delay: Seconds between two characters (stream) or lines (trace).
        color: Use ANSI colors in the visualization.
        resume: Keep the results already saved in the output file.
        retries: Retries after a transient model failure.
        out: Where the visualization is written (default: stdout).
    """

    model_config = ConfigDict(arbitrary_types_allowed=True)

    stream: bool = False
    trace: bool = False
    delay: float = Field(default=0.0, ge=0)
    color: bool = False
    resume: bool = False
    retries: int = Field(default=2, ge=0)
    out: Any = None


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
    parser.add_argument(
        "--model",
        default=DEFAULT_MODEL,
        help=f"Hugging Face model name (default: {DEFAULT_MODEL})",
    )
    parser.add_argument(
        "--stream",
        action="store_true",
        help="show the answer being typed live, like a chat assistant",
    )
    parser.add_argument(
        "--trace",
        action="store_true",
        help="show each step: encode, constrained choice, decode",
    )
    parser.add_argument(
        "--delay",
        type=float,
        default=0.0,
        help="seconds between characters in --stream (e.g. 0.02) or "
        "between lines in --trace",
    )
    parser.add_argument(
        "--no_color", action="store_true", help="no ANSI colors"
    )
    parser.add_argument(
        "--resume",
        action="store_true",
        help="keep the results already saved in the output file",
    )
    return parser.parse_args(argv)


def load_model(name: Optional[str] = None) -> Any:
    """Instantiate the provided ``llm_sdk`` model.

    Args:
        name: Hugging Face model name (the SDK default when None).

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
        model = model_class(model_name=name) if name else model_class()
    except Exception as exc:  # the SDK may raise anything while loading
        raise ModelLoadError(f"Cannot load the model: {exc}") from exc
    return model


def run(
    functions_path: Path,
    input_path: Path,
    output_path: Path,
    model: Optional[Any] = None,
    options: Optional[RunOptions] = None,
    model_name: Optional[str] = None,
) -> int:
    """Process every prompt and write the result file.

    Args:
        functions_path: Functions definition JSON file.
        input_path: Prompts JSON file.
        output_path: Where the results are written.
        model: Language model to use (loaded from llm_sdk when None).
        options: Visualization, resume and retry options.
        model_name: Model to load when ``model`` is None.

    Returns:
        0 when every prompt was processed and the result file is valid,
        1 otherwise.
    """
    opts = options or RunOptions()
    functions = load_functions(functions_path)
    prompts = load_prompts(input_path)
    if model is None:
        model = load_model(model_name)
    tokenizer = Tokenizer.from_model(model)
    observer: Optional[TerminalVisualizer] = None
    if opts.stream or opts.trace:
        observer = TerminalVisualizer(
            mode="trace" if opts.trace else "stream",
            delay=opts.delay,
            color=opts.color,
            out=opts.out,
        )
    decoder = ConstrainedDecoder(
        llm=model,
        tokenizer=tokenizer,
        functions=functions,
        observer=observer,
        top_k=3 if opts.trace else 0,
    )
    for name in decoder.skipped:
        print(
            f"Warning: '{name}' ignored (unsupported parameter type).",
            file=sys.stderr,
        )
    texts = [item.prompt for item in prompts]
    results: list[FunctionCallResult] = []
    if opts.resume:
        results = load_existing_results(output_path, texts)
        if results:
            print(f"Resuming: {len(results)} result(s) already saved.")
    done: dict[str, FunctionCallResult] = {r.prompt: r for r in results}
    failures = 0
    started = time.perf_counter()
    try:
        for number, text in enumerate(texts, start=1):
            if number <= len(results):
                continue
            if text in done:  # same request twice: same answer
                results.append(done[text])
                continue
            calls_before = decoder.llm_calls
            prompt_started = time.perf_counter()
            notes: list[str] = []
            try:
                result = decode_with_recovery(
                    decoder, text, retries=opts.retries, notes=notes
                )
            except DecodingError as exc:
                failures += 1
                print(
                    f"[{number}/{len(texts)}] skipped ({exc})",
                    file=sys.stderr,
                )
                continue
            except Exception as exc:  # transient errors that kept failing
                failures += 1
                print(
                    f"[{number}/{len(texts)}] skipped (model error: {exc})",
                    file=sys.stderr,
                )
                continue
            results.append(result)
            done[text] = result
            write_results(output_path, results)  # checkpoint
            print(
                f"[{number}/{len(texts)}] {result.name} "
                f"({time.perf_counter() - prompt_started:.1f}s, "
                f"{decoder.llm_calls - calls_before} LLM calls)"
            )
            for note in notes + [f"warning: {w}" for w in decoder.warnings]:
                print(f"    {note}", file=sys.stderr)
    except KeyboardInterrupt:
        write_results(output_path, results)
        print(
            f"Interrupted: {len(results)} result(s) saved in {output_path} "
            "(use --resume to continue).",
            file=sys.stderr,
        )
        return 1
    elapsed = time.perf_counter() - started
    write_results(output_path, results)
    print(
        f"{len(results)} result(s) written to {output_path} in "
        f"{elapsed:.1f}s ({decoder.llm_calls} LLM calls, "
        f"{decoder.cache_hits} avoided by the cache)"
    )
    problems = validate_results(
        functions, [result.model_dump() for result in results]
    )
    for problem in problems:
        print(f"Invalid output: {problem}", file=sys.stderr)
    return 0 if failures == 0 and not problems else 1


def main(argv: Optional[Sequence[str]] = None) -> int:
    """Program entry point; never lets an exception escape."""
    args = parse_args(argv)
    if args.model_dir is not None:
        # Must be set before llm_sdk (huggingface_hub) is imported.
        os.environ["HF_HOME"] = str(args.model_dir.expanduser().resolve())
    try:
        options = RunOptions(
            stream=args.stream,
            trace=args.trace,
            delay=args.delay,
            color=not args.no_color and sys.stdout.isatty()
            and "NO_COLOR" not in os.environ,
            resume=args.resume,
        )
        return run(
            args.functions_definition,
            args.input,
            args.output,
            options=options,
            model_name=args.model,
        )
    except (DataFileError, VocabularyError, ModelLoadError) as exc:
        print(f"Error: {exc}", file=sys.stderr)
    except KeyboardInterrupt:
        print("Interrupted.", file=sys.stderr)
    except Exception as exc:  # last safety net: report, do not crash
        print(f"Unexpected error: {exc}", file=sys.stderr)
    return 1
