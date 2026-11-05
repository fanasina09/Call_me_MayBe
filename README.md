*This project has been created as part of the 42 curriculum by <login1>[, <login2>[, <login3>]].*

# call me maybe — Introduction to function calling in LLMs

## Description

**Goal.** Large Language Models understand natural language but do not naturally produce structured, machine-executable output. This project builds a **function calling tool**: given a natural-language prompt, it does *not* answer the question, it returns the function to call and its typed arguments.

Example: for the prompt `"What is the sum of 40 and 2?"` the program returns

```json
{"prompt": "What is the sum of 40 and 2?", "name": "fn_add_numbers", "parameters": {"a": 40.0, "b": 2.0}}
```

**Overview.**
- Model: **Qwen/Qwen3-0.6B** (small, notoriously unreliable at JSON when simply prompted: ~30% success).
- Technique: **constrained decoding**. At each generation step the logits of every token that would break the JSON structure or the expected schema are set to `-inf`, so the output is guaranteed to be valid and schema-compliant, independently of the model's size.
- The function is chosen **by the LLM** (no heuristics, no keyword matching).
- Input: `functions_definition.json` (available functions) and `function_calling_tests.json` (prompts).
- Output: `data/output/function_calling_results.json`.

**Constraints of the project.**
- Python **3.10+**, **flake8** compliant, fully type-hinted and checked with **mypy**, PEP 257 docstrings.
- All classes use **pydantic** for validation. Allowed packages: `numpy`, `json`, `pydantic`.
- Forbidden: `dspy` or any similar package, `pytorch`, `huggingface` package, `transformers`, `outlines`, etc. used directly by our code.
- No use of private methods or attributes of the `llm_sdk` package.
- Graceful error handling everywhere (try/except, context managers); the program must never crash and must print clear error messages.
- No hardcoded solutions based on the provided examples: the input files change during peer review.

## Instructions

### Requirements
- Python 3.10 or later
- [`uv`](https://docs.astral.sh/uv/)

### Installation

```bash
make install        # runs: uv sync
```

The reviewer and the moulinette only run `uv sync`. `numpy` and `pydantic` are declared in `pyproject.toml` and locked in `uv.lock`. `llm_sdk/` is copied at the root, next to `src/`.

### Execution

```bash
make run
# or, explicitly:
uv run python -m src [--functions_definition <function_definition_file>] [--input <input_file>] [--output <output_file>]
```

By default the program reads from `data/input/` and writes to `data/output/`:

```bash
uv run python -m src \
  --functions_definition data/input/functions_definition.json \
  --input data/input/function_calling_tests.json \
  --output data/output/function_calling_results.json
```

### Makefile rules

| Rule | Description |
|---|---|
| `install` | Install dependencies (`uv sync`) |
| `run` | Run the main script |
| `debug` | Run the main script with `pdb` |
| `clean` | Remove `__pycache__`, `.mypy_cache`, and other caches |
| `lint` | `flake8 .` and `mypy . --warn-return-any --warn-unused-ignores --ignore-missing-imports --disallow-untyped-defs --check-untyped-defs` |
| `lint-strict` | (optional) `flake8 .` and `mypy . --strict` |

### Repository layout

```
.
├── src/                  # implementation (run with: python -m src)
├── llm_sdk/              # provided package (copied, unmodified)
├── data/
│   └── input/            # functions_definition.json, function_calling_tests.json
├── pyproject.toml
├── uv.lock
├── Makefile
├── .gitignore
└── README.md
```

`data/output/` is **not** committed: it is generated during the peer review.

### Input files

`data/input/function_calling_tests.json`: array of prompts.

```json
[
  {"prompt": "What is the sum of 2 and 3?"},
  {"prompt": "Greet shrek"},
  {"prompt": "Reverse the string 'hello'"}
]
```

`data/input/functions_definition.json`: available functions (name, description, parameters with types, return type).

```json
[
  {
    "name": "fn_add_numbers",
    "description": "Add two numbers together and return their sum.",
    "parameters": {"a": {"type": "number"}, "b": {"type": "number"}},
    "returns": {"type": "number"}
  },
  {
    "name": "fn_greet",
    "description": "Generate a greeting message for a person by name.",
    "parameters": {"name": {"type": "string"}},
    "returns": {"type": "string"}
  },
  {
    "name": "fn_reverse_string",
    "description": "Reverse a string and return the reversed result.",
    "parameters": {"s": {"type": "string"}},
    "returns": {"type": "string"}
  }
]
```

Both files may contain invalid JSON or be missing entirely: this is handled with clear error messages and no crash.

### Output format

A single file, `data/output/function_calling_results.json`: a JSON array where each object contains **exactly** these keys:

- `prompt` (string): the original natural-language request
- `name` (string): the name of the function to call
- `parameters` (object): all required arguments, with the correct types

```json
[
  {
    "prompt": "What is the sum of 2 and 3?",
    "name": "fn_add_numbers",
    "parameters": {"a": 2.0, "b": 3.0}
  },
  {
    "prompt": "Reverse the string 'hello'",
    "name": "fn_reverse_string",
    "parameters": {"s": "hello"}
  }
]
```

Validation rules: valid JSON (no trailing commas, no comments); keys and types match `functions_definition.json` exactly; no extra keys or prose; all required arguments present; argument types match the definition (number, string, boolean, ...).

## Algorithm explanation

The generation pipeline is: `Prompt -> Tokenization -> Input IDs -> LLM -> Logits -> Next token selection`, repeated token by token (each generated token is appended to the input). Constrained decoding intervenes at the last step:

1. The model produces logits for all tokens in the vocabulary.
2. We determine which tokens keep **both** a valid JSON structure **and** compliance with the expected schema.
3. The logits of all other tokens are set to `-inf`.
4. We select (argmax) only among the remaining valid tokens.

**Vocabulary mapping.** The vocabulary file (`get_path_to_vocab_file()`) gives the correspondence between token IDs and token strings. It is loaded once and used to know, for any token, the exact text it would append to the output (taking into account markers such as `Ġ` for a leading space).

**Step 1 — choosing the function (done by the LLM).** The prompt given to the model contains the user request and the list of available functions (names and descriptions). The output prefix is forced to `{"name": "` and the model then generates the function name under constraint: at each step only tokens that continue the name of at least one existing function are allowed (prefix matching over the set of names). When a name is complete, only the closing quote is allowed. The model's logits decide which function is selected, not heuristics.

**Step 2 — generating the parameters.** Once the function is known, its parameter schema drives a small state machine that emits the structure (`, "parameters": {`, key names, `:`, separators, closing braces) as forced tokens, and lets the model fill only the **values**, constrained by type:
- `number`: only tokens made of digits, an optional leading `-`, and at most one `.` (and exponent if supported) are allowed; the value can only be closed by a valid terminator (`,` or `}`) once it forms a valid number.
- `string`: any token that does not break JSON string rules is allowed (escaping of `"`, `\`, control characters); the closing quote ends the value.
- `boolean`: only `true` / `false`.
- Other types defined in the schema are handled by extending the same state machine.

**Guarantees.** Because only schema-valid tokens can ever be selected, every output is parseable JSON with the right keys and types. The final result is additionally validated with pydantic before being written. The `prompt` field is added by the program itself (copied from the input), not generated by the model.

> TODO: adjust this section to match your final implementation (token masking strategy, number handling, caching, stop conditions).

## Design decisions

- **Pydantic models** for function definitions, prompts, and results (required by the subject), giving validation of input files and of the final output.
- **Separation of concerns**: input loading/validation, vocabulary handling, constrained decoder, generation loop, output writing, and CLI live in separate modules in `src/`.
- **Use of the public SDK API only** (`get_logits_from_input_ids`, `get_path_to_vocab_file`, `encode`, `decode`); no private methods or attributes of `llm_sdk`.
- **Structure forced, values generated**: fixed JSON scaffolding is emitted deterministically; the model's capacity is spent only on the function choice and the argument values.
- **Schema-driven**: nothing is hardcoded for the example functions; the decoder is built from whatever `functions_definition.json` contains.
- **Error handling**: missing files, invalid JSON, invalid schemas, empty inputs, and model/tokenizer failures produce clear messages and a clean exit rather than a traceback. Files are always opened with context managers.
- **Output folder** is created if it does not exist (it is not committed).

> TODO: add your own decisions (data structures, caching of token texts, handling of numbers and special characters, etc.).

## Performance analysis

Targets from the subject:
- **Accuracy**: 90%+ correct function selection and argument extraction.
- **Reliability**: 100% valid JSON, schema-compliant outputs.
- **Speed**: all test prompts processed in under 5 minutes on standard hardware.
- **Robustness**: graceful handling of malformed inputs, missing files, and edge cases.

> TODO: fill in with your measured results, e.g.:
> - Accuracy: X / N prompts correct (function + arguments) on the provided tests and on your own extra tests.
> - Validity: N / N outputs parse and validate against the schema.
> - Speed: total time and average time per prompt, machine used (CPU/GPU).
> - Optimizations used (caching of vocabulary strings, precomputed token masks, KV-cache if applicable).

## Challenges faced

> TODO: document the difficulties you actually encountered and how you solved them. Typical topics: mapping tokens to strings (leading-space markers such as `Ġ`), tokens spanning several JSON characters, constraining numbers token by token, escaping inside strings, deciding when a value ends, ambiguous prompts, runtime of masking over a large vocabulary.

## Testing strategy

- Unit tests (`pytest` or `unittest`, not submitted or graded) covering the loader, the constraint logic, and the output validation.
- End-to-end runs with `make run`, then checking that `data/output/function_calling_results.json` exists, is valid JSON, has exactly the keys `prompt`, `name`, `parameters`, and that names and argument types match `functions_definition.json`.
- Edge cases: empty strings, large numbers, special characters, wrong types, ambiguous prompts, functions with multiple parameters, new function sets and new prompts (no reliance on the provided examples).
- Error cases: missing input files, invalid JSON, empty arrays, unwritable output path.
- Static checks: `make lint` (and optionally `make lint-strict`).

## Example usage

```bash
# Install
make install

# Run with default paths (reads data/input/, writes data/output/)
make run

# Run with explicit paths
uv run python -m src \
  --functions_definition data/input/functions_definition.json \
  --input data/input/function_calling_tests.json \
  --output data/output/function_calling_results.json

# Debug and lint
make debug
make lint
```

## Bonus (optional)

> List here only the bonus features that are **implemented and working** (you may be asked to demonstrate them): support for multiple models beyond Qwen3-0.6B, re-implemented tokenizer (using only `get_logits_from_input_ids` and `get_path_to_vocab_file`), advanced error recovery, performance optimizations (caching, batching), comprehensive test suite, visualization of the generation process, nested function arguments, public `encode`/`decode` implementation, and a demonstration of how encoding/decoding integrate with constrained decoding. Remove this section if none apply.

## Resources

**References**
- Qwen3 model card: https://huggingface.co/Qwen/Qwen3-0.6B
- Byte-Pair Encoding / tokenization (Hugging Face tokenizers course): https://huggingface.co/learn/nlp-course/chapter6/5
- JSON specification (RFC 8259): https://datatracker.ietf.org/doc/html/rfc8259
- Pydantic documentation: https://docs.pydantic.dev
- uv documentation: https://docs.astral.sh/uv/
- flake8: https://flake8.pycqa.org — mypy: https://mypy.readthedocs.io — PEP 257: https://peps.python.org/pep-0257/
- Articles on constrained / structured decoding for LLMs (e.g. grammar-constrained decoding, logit masking)

**Use of AI**

> TODO: describe honestly, per task and per part of the project, how AI was used. For example: understanding the generation pipeline and the idea of constrained decoding; help drafting the Makefile and `.gitignore`; help structuring this README; reviewing edge cases for tests. State which parts of the code you wrote yourself and that you reviewed, tested, and fully understand everything that was AI-assisted (peer review requires you to explain it).
