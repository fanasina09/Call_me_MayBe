*This project has been created as part of the 42 curriculum by faharila.*

# call me maybe

Introduction to function calling in LLMs.

## Description

Large language models are good with natural language but unreliable at producing
structured output, especially small ones. This project translates a natural-language
prompt into a **function call** (a function name plus typed arguments) instead of
answering the question directly.

For example, `"What is the sum of 40 and 2?"` produces:

```json
{"prompt": "What is the sum of 40 and 2?", "name": "fn_add_numbers", "parameters": {"a": 40.0, "b": 2.0}}
```

The model used is `Qwen/Qwen3-0.6B`. Its output is guided by **constrained decoding**:
at each generation step the logits of tokens that would break the JSON structure or the
schema from `functions_definition.json` are set to `-inf`, so the result is always
valid and parseable.

## Instructions

### Requirements

- Python 3.10 or later
- [uv](https://docs.astral.sh/uv/)

### Installation

```bash
make install    # uv sync + download of Qwen/Qwen3-0.6B (Hugging Face cache)
```

`uv sync` alone is enough to run the project: the provided `llm_sdk/` package is
declared as a local dependency and installs `torch`, `transformers` and
`huggingface-hub`. The model is then downloaded automatically at the first run if
`make model` was not run before.

### Choosing where the model is stored

The model is stored in the Hugging Face cache (`~/.cache/huggingface` by default).
To use another folder:

```bash
make install HF_HOME=/path/to/folder              # via the Makefile
uv run python -m src --model_dir /path/to/folder  # or with the option
```

### Execution

```bash
make run
# or, with custom paths:
uv run python -m src \
    --functions_definition data/input/functions_definition.json \
    --input data/input/function_calling_tests.json \
    --output data/output/function_calling_results.json
```

By default, inputs are read from `data/input/` and the result is written to `data/output/`.

### Other Makefile rules

| Rule          | Description                                      |
|---------------|--------------------------------------------------|
| `make debug`  | Run the program under `pdb`                      |
| `make lint`   | `flake8` and `mypy` with the mandatory flags     |
| `make lint-strict` | `flake8` and `mypy --strict`                |
| `make test`   | Run the unit tests                               |
| `make clean`  | Remove caches and generated output               |

## Algorithm explanation

The answer is never generated freely. For each prompt, the program builds a text
prompt (list of functions + the request) that ends with `{"name": "`, then builds
the rest of the JSON `{"name": ..., "parameters": {...}}` step by step:

1. **Vocabulary.** The vocabulary file maps token strings to ids. Tokens use the
   byte-level BPE alphabet (`Ġ` stands for a space), so each token is converted back
   to the raw bytes it represents (`src/vocabulary.py`). From these bytes, sets of
   token ids are precomputed once: numeric tokens, tokens that may follow a number,
   tokens that are safe inside a JSON string, and tokens that contain a closing quote.
2. **Forced parts.** Keys and punctuation (`", "parameters": {`, `"a": `, ...) are
   not generated: the text is appended to the context and encoded just before the
   next model call. The model is never asked to produce structure.
3. **Function name.** The candidates are the known function names (each followed by
   its closing quote). At each step, only the tokens whose bytes are a prefix of the
   remaining part of a candidate are allowed. The model picks the best of them, so the
   name is always one of the defined functions and the choice is made by the LLM.
4. **Arguments, by type from the schema.**
   - `number` / `integer`: only the tokens that keep the text a valid JSON number
     prefix (checked with a regular expression) are allowed. Once the number is
     complete, it ends when the best "terminator" token (`,`, `}`, whitespace) scores
     higher than the best digit token.
   - `string`: only tokens without `"`, `\` or control characters are allowed, plus
     tokens containing the closing quote, which end the string. The raw bytes are
     decoded as UTF-8 at the end.
   - `boolean`: same prefix mechanism as the function name with `true` / `false`.
5. **Selection.** At every constrained step the model's logits are read, every
   token outside the allowed set is ignored (equivalent to setting its logit to
   `-inf`), and the highest remaining logit is chosen (greedy decoding, with NumPy).

Because every token is checked against the structure and the schema, the output
always parses and always matches `functions_definition.json`, whatever the model
"wants" to say.

## Design decisions

- **Protocol-based model access** (`LanguageModel`): the decoder only needs
  `get_logits_from_input_ids`, `get_path_to_vocab_file` and `encode`, so it can be
  tested with a fake model, without downloading Qwen.
- **Byte-level handling**: strings are accumulated as bytes and decoded at the end,
  so tokens that contain only part of a multi-byte character are still usable.
- **Pydantic everywhere** (`src/models.py`): input files and output entries are
  validated, and clear error messages are shown for malformed files.
- **Per-prompt error handling**: a failure on one prompt is reported and does not
  stop the others; the program never ends with an unhandled exception.
- **No heuristics for the choice of function**: the LLM chooses among the allowed
  names; nothing is hardcoded from the example files.
- **Known limits**: parameter types other than `number`, `integer`, `string` and
  `boolean` are not supported (such functions are ignored with a warning), and
  strings cannot contain backslashes or control characters.

## Performance analysis

*(To complete: accuracy, speed and reliability, with measured numbers.)*

## Challenges faced

*(To complete: difficulties encountered and how they were solved.)*

## Testing strategy

The unit tests (`make test`, pytest) use a fake language model, so they run without
the real model:

- an "oracle" model that prefers the characters of a known answer checks that
  numbers, integers, strings (including the empty string) and booleans are decoded
  correctly;
- a purely **random** model (30 seeds) checks that the output is still valid and
  matches the schema even when the model has no useful opinion;
- tests of the vocabulary conversion, of invalid or missing input files, and of
  the full pipeline output format (exact keys).

*(To complete: add the manual tests done with the real Qwen3-0.6B model: ambiguous
prompts, large numbers, special characters, and the measured results.)*

## Example usage

```bash
uv run python -m src
cat data/output/function_calling_results.json
```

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

## Resources

- [Qwen3 model card](https://huggingface.co/Qwen/Qwen3-0.6B)
- [Pydantic documentation](https://docs.pydantic.dev/)
- [uv documentation](https://docs.astral.sh/uv/)
- [JSON specification (json.org)](https://www.json.org/)
- Articles and tutorials on constrained decoding and structured generation with LLMs

### Use of AI

*(To complete: state for which tasks and which parts of the project AI was used, for example explanations of concepts, help with debugging, or drafting of the Makefile and README skeleton. Everything must be understood and reviewed by the author.)*
