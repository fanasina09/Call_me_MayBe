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
make install    # uv sync + download of Qwen/Qwen3-0.6B
```

`uv sync` alone is enough to run the project: the provided `llm_sdk/` package is
declared as a local dependency and installs `torch`, `transformers` and
`huggingface-hub`. The model is then downloaded automatically at the first run if
`make model` was not run before.

### Choosing where everything is stored

The `Makefile` keeps the virtual environment, the `uv` cache and the Hugging Face
model in one folder, `WORKDIR`. By default it is `.workdir/` inside the project
(ignored by git), so it works for everyone. `torch` and the model are large: to
store them elsewhere (for example in the goinfre), set `WORKDIR` once:

```bash
export WORKDIR=/path/to/goinfre/call_me_maybe
make install
```

or only for one command: `make install WORKDIR=/path/to/folder`. Use the same
`WORKDIR` for the later `make` commands. Inside it: `venv/`, `uv-cache/` and
`huggingface/`.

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
| `make model`  | Download the LLM (Qwen3-0.6B)                    |
| `make validate` | Check the result file against the subject rules |
| `make debug`  | Run the program under `pdb`                      |
| `make lint`   | `flake8` and `mypy` with the mandatory flags     |
| `make lint-strict` | `flake8` and `mypy --strict`                |
| `make test`   | Run the unit tests                               |
| `make stream` | **Bonus**: answers typed live, like a chat assistant |
| `make trace`  | **Bonus**: every step (encode, constraint, decode) |
| `make compare-tokenizer` | **Bonus**: our tokenizer vs the SDK's `encode` |

`make run MODEL=<huggingface name>` uses another model, `make run ARGS="--resume"`
adds options (see the Bonus section).
| `make clean`  | Remove caches and generated output               |

## Algorithm explanation

The answer is never generated freely. Each prompt is processed in two short steps
(the SDK recomputes the whole context for every token, so shorter contexts mean a
faster program):

- **Step 1, function selection** (`src/prompts.py`, `build_selection_prompt`): the
  prompt lists the functions and the request, and ends with `Function name: "`. The
  model only writes the name of the function.
- **Step 2, arguments** (`build_arguments_prompt`): a new, shorter prompt describes
  only the chosen function, with a tiny example built from its parameter types, and
  ends with `Arguments: {`. The model only writes the values.

In both steps, the decoder (`src/decoder.py`) builds the text as follows:

1. **Vocabulary.** The vocabulary file maps token strings to ids. Tokens use the
   byte-level BPE alphabet (`Ġ` stands for a space), so each token is converted back
   to the raw bytes it represents (`src/vocabulary.py`). From these bytes, sets of
   token ids are precomputed once: numeric tokens, tokens that may follow a number,
   tokens usable inside a string value, and tokens that contain a closing quote.
2. **Forced parts.** Keys and punctuation (`"a": `, `, `, ...) are not generated: the
   text is appended to the context and encoded just before the next model call. The
   model is never asked to produce structure.
3. **Function name.** The candidates are the known function names (each followed by
   its closing quote). The model only decides where the candidates differ: a text
   shared by all the remaining candidates (such as `fn_`) is forced without a model
   call. At each decision, only the tokens whose bytes are a prefix of the remaining
   part of a candidate are allowed, so the name is always one of the defined
   functions and the choice is made by the LLM.
4. **Arguments, by type from the schema.**
   - `number` / `integer`: only the tokens that keep the text a valid JSON number
     prefix (checked with a regular expression) are allowed. Once the number is
     complete, it ends when the best "terminator" token (`,`, `}`, whitespace) scores
     higher than the best digit token.
   - `string`: the value is generated as raw text: every token without a control
     character or `"` is allowed, backslashes included, and a token containing the
     closing quote ends the string. The raw bytes are decoded as UTF-8 at the end and
     `json` escapes them when the result file is written (`\d+` is stored as
     `"\\d+"`).
   - **regular expressions** (a string parameter named `regex`, `pattern`, ...): same
     as a string, but the string is only allowed to end if the text compiles with
     Python's `re` module (so an unclosed `[` or `(` can never be the final answer).
     If the length limit is reached first, the open `[` / `(` are closed
     (`repair_regex`). The prompt of such a function also contains examples of the
     expected Python `re` syntax (`\d+`, `[aeiouAEIOU]`, a plain word).
   - `boolean`: same mechanism as the function name with `true` / `false`.
5. **Selection.** At every constrained step the model's logits are read, every
   token outside the allowed set is ignored (equivalent to setting its logit to
   `-inf`), and the highest remaining logit is chosen (greedy decoding, with NumPy).

Because every token is checked against the structure and the schema, the output
always parses and always matches `functions_definition.json`, whatever the model
"wants" to say. If a value cannot be generated at all (which should not happen with
a real model), it gets a default value of its type (`0.0`, `0`, `""`, `false`) and
a warning is printed, so there is always one valid entry per prompt.

## Design decisions

- **Narrow model access**: the decoder only needs `get_logits_from_input_ids`, and the
  tokenizer only needs the *paths* of the tokenizer files (`get_path_to_vocab_file`
  and, when available, `get_path_to_merges_file`), so the decoder can be tested with a
  fake model, without downloading Qwen. The SDK's `encode` / `decode` are never used.
- **Pydantic for every class** (subject rule): `Vocabulary`, `Tokenizer`,
  `ConstrainedDecoder`, `GenerationContext`, `GenerationEvent`, `TerminalVisualizer`
  and `RunOptions` are `BaseModel`s, like the data models.
- **Byte-level handling**: strings are accumulated as bytes and decoded at the end,
  so tokens that contain only part of a multi-byte character are still usable.
- **Pydantic everywhere** (`src/models.py`): input files and output entries are
  validated, and clear error messages are shown for malformed files.
- **Per-prompt error handling**: a failure on one prompt is reported and does not
  stop the others; the program never ends with an unhandled exception.
- **No heuristics for the choice of function**: the LLM chooses among the allowed
  names; nothing is hardcoded from the example files.
- **Two short prompts instead of one long one**: the context is sent again at every
  generated token, so the arguments are extracted with a prompt that only describes
  the chosen function (about 440 characters for a simple function, against 780 for
  the single prompt used before).
- **Few model calls**: text that is not a decision (the shared beginning of the
  function names, the end of `true` / `false`, the keys) is forced, not generated.
- **Raw strings, escaped at the end**: values are generated as raw text and escaped
  by `json`, so a regex or a Windows path with backslashes is correct in the result
  file, and the examples in the prompt show the same raw form.
- **Parameter names for regexes**: a string parameter whose name contains `regex` or
  `pattern` is treated as a regular expression (compilable, with examples in the
  prompt). This only changes how a value is written, never which function is chosen.
- **Validated output**: `src/validate.py` (also `make validate`) checks the result
  file against the rules of the subject: exact keys, existing function, all the
  parameters and no other, correct types, one entry per prompt, in order. The program
  also runs these checks on its own result.
- **Known limits**: parameter types other than `number`, `integer`, `string`,
  `boolean`, `array` and `object` are not supported (such functions are ignored with a
  warning); an `array` needs an `items` type and an `object` its `properties`; arrays
  have at least one item (at most 16); a string
  cannot contain a control character (newline, tab) or a double quote; numbers are
  written without exponent.

## Performance analysis

Measured without the model (synthetic vocabulary of 151,643 tokens, the size of
Qwen's): loading the vocabulary takes about 0.2 s and the work done by this program
for one generated token (list to array conversion and token masks) about 3 ms. The
rest of the time is the model: one forward pass per generated token, on a context
that grows with the prompt.

The program prints, for each prompt, the chosen function, the time and the number of
model calls, then the totals:

```
[7/9] fn_substitute_string_with_regex (12.3s, 31 LLM calls)
9 result(s) written to data/output/function_calling_results.json in 61.8s (240 LLM calls)
```

(The numbers above only show the format.)

*(To complete: accuracy (share of correct function names and arguments on your test
prompts), total time on your machine (the subject asks for less than 5 minutes) and
reliability (valid output for every prompt), with the numbers printed by the program
and by `make validate`.)*

## Bonus

Every bonus of the subject is implemented in the code and can be shown with a command.

| Bonus | Where | How to show it |
|-------|-------|----------------|
| Other LLM models | `--model`, `src/vocabulary.py` | `make run MODEL=Qwen/Qwen3-1.7B` |
| Own tokenizer, no SDK `encode` / `decode` | `src/tokenizer.py` | `make compare-tokenizer` |
| Public `encode` and `decode` | `Tokenizer.encode`, `Tokenizer.decode` | `make trace` |
| Encode / decode with constrained decoding | `src/decoder.py`, `src/events.py` | `make trace` |
| Error recovery | `src/recovery.py`, `src/files.py` | `--resume`, Ctrl+C |
| Caching | `ConstrainedDecoder` logits cache, tokenizer caches | the end line of `make run` |
| Visualization | `src/visualize.py` | `make stream`, `make trace` |
| Nested arguments | `array` / `object` in `src/models.py` and the decoder | `tests/test_bonus.py` |
| Test suite | `tests/` | `make test` |

### Animated output (`make stream`)

The JSON answer is typed live, character by character, like a chat assistant. Text
imposed by the constraint (keys, braces, quotes) is dim; tokens chosen by the model
are bold green. `--delay 0.02` sets the speed (seconds per character), `--no_color`
removes the colors (they are also off when the output is not a terminal or when
`NO_COLOR` is set). Strings are shown as raw text, exactly as the model writes them:
the result file contains the same text, escaped by `json`.

### Generation trace (`make trace`)

One line per step shows how the tokenizer and the constrained decoding work together:

```
[args] prompt built (330 chars)
  forced '"name": '  (no model call)
  encode 'Extract the arguments...' -> 330 token(s) [69, 120, ...]   <- our encode
  step   2 's' id=115 allowed 230/262 (87.79%) [model]              <- constraint
           raw top: 's'=10.0, ...                                    <- raw logits
  forced '"'  (no model call)
```

Text is turned into ids by `Tokenizer.encode`, the constraint keeps only the allowed
ids among the whole vocabulary, the model picks the best one, and the chosen id is
turned back into text by `Tokenizer.decode`. The tests check that
`decode(encode(text)) == text` for every event.

### Own tokenizer (`src/tokenizer.py`)

The main code never calls the SDK's `encode` / `decode`. It uses `get_logits_from_input_ids`
and the *paths* of the tokenizer files given by the SDK (`get_path_to_vocab_file`, and
`get_path_to_merges_file` / `get_path_to_tokenizer_file` when they exist). `Tokenizer`
implements byte-level BPE: the text is split in words (Qwen2 pattern written for the
standard `re` module), each word is turned to bytes and the merges of `merges.txt` are
applied by priority. Without merges, or for SentencePiece vocabularies, it falls back
to a longest-match on the bytes of the vocabulary. It exposes `encode(text)` and
`decode(ids)`, with caches (words and whole texts).
`tools/compare_tokenizer.py` (`make compare-tokenizer`) compares it with the SDK on
sample texts; it is the only place where the SDK's `encode` appears, as a reference.

### Other models

`--model NAME` is passed to `Small_LLM_Model(model_name=NAME)` and `make model`
downloads that model. The vocabulary style is detected: byte-level (`Ġ`, GPT-2 /
Qwen / Llama 3) or SentencePiece (`▁`, `<0xNN>` byte tokens, Llama 2 / Mistral).
Special tokens are ignored, and only the real vocabulary size of the logits is used.

### Nested arguments

Parameters of type `array` (with `items`) and `object` (with `properties`) are
generated recursively: `{"type": "array", "items": {"type": "number"}}`, arrays of
arrays, objects inside arrays, and so on. The structure is forced (`[`, `, `, `]`,
the keys); the model only chooses the values, and, after each item, between `,`
(another item) and `]` (the end) by comparing the logits of these two groups of tokens.
The prompts describe such types (`array<number>`, `object{x: number}`) and show an
example. The validator checks nested values too.

### Performance: caching and batching

- A small LRU cache of logits (keyed by the token ids) avoids asking the model twice for
  the same context: for example, after a number ends, the decision "another item or
  end of the array" uses the logits already computed (`... avoided by the cache` is
  printed at the end of a run).
- Words and texts are cached in the tokenizer; forbidden/allowed token sets are
  precomputed once per vocabulary and per candidate list.
- **Batching**: the SDK only exposes `get_logits_from_input_ids` for one sequence, so
  several sequences cannot be sent to the model together. The batching that is
  possible is done instead: all the forced pieces (keys, punctuation, shared prefixes)
  are queued and encoded **together** in one `encode` call and cost **zero** model
  calls. Identical prompts in the input file are decoded once.

### Error recovery

1. A parameter that cannot be generated gets a default value of its type (and a
   warning), so the entry still matches the schema.
2. A failure of the model (out of memory, runtime error) is retried (twice by default).
3. A prompt that cannot be decoded is retried with *compact* prompts (shorter, without
   examples), then reported and skipped without stopping the others.
4. The result file is written after **every** prompt, atomically (temporary file
   renamed), also when interrupted with Ctrl+C. `--resume` continues from the saved
   results: prompts already done are not computed again.

### Test suite

`make test` runs about 130 tests with a fake model (so they run in a few seconds,
without the real LLM): see the Testing strategy section. `make lint-strict` also
passes `flake8` and `mypy --strict` on `src/`, `tests/` and `tools/`.

### Command line options

| Option | Description |
|--------|-------------|
| `--model NAME` | Hugging Face model (default `Qwen/Qwen3-0.6B`) |
| `--stream` | Type the answers live |
| `--trace` | Show every step |
| `--delay S` | Seconds per character (`--stream`) or per line (`--trace`) |
| `--no_color` | No ANSI colors |
| `--resume` | Keep the results already saved in the output file |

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
- regular expressions with backslashes (`\d+`, `[aeiouAEIOU]`, `\s+`, groups, a
  literal backslash) are decoded unchanged, compile, and are stored correctly escaped
  in the result file; a regex that the model tries to end while a `[` is still open is
  never returned unclosed;
- the number of model calls is checked (the shared part of the function names is not
  generated), and a model that cannot write numbers produces default values;
- tests of the vocabulary conversion, of invalid or missing input files, of the full
  pipeline output format (exact keys) and of the result validator;
- bonus features (`tests/test_tokenizer.py`, `tests/test_bonus.py`): the tokenizer
  (merges, round trips, SentencePiece style), nested arguments (also with the random
  model), the logits cache, the generation events, the two visualization modes,
  error recovery (flaky model, compact prompts), resume, interruption and `--model`.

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
  },
  {
    "prompt": "Replace all numbers in \"Hello 34 I'm 233 years old\" with NUMBERS",
    "name": "fn_substitute_string_with_regex",
    "parameters": {
      "source_string": "Hello 34 I'm 233 years old",
      "regex": "\\d+",
      "replacement": "NUMBERS"
    }
  }
]
```

In JSON, the backslash of the regex `\d+` is written `\\d+`; once the file is read,
the value is the regex `\d+`.

## Resources

- [Qwen3 model card](https://huggingface.co/Qwen/Qwen3-0.6B)
- [Pydantic documentation](https://docs.pydantic.dev/)
- [uv documentation](https://docs.astral.sh/uv/)
- [JSON specification (json.org)](https://www.json.org/)
- Articles and tutorials on constrained decoding and structured generation with LLMs

**Function calling**

- [Function calling guide (OpenAI)](https://platform.openai.com/docs/guides/function-calling)
- [Tool use overview (Anthropic)](https://docs.claude.com/en/docs/agents-and-tools/tool-use/overview)
- [Berkeley Function Calling Leaderboard](https://gorilla.cs.berkeley.edu/leaderboard.html)
- [Gorilla: Large Language Model Connected with Massive APIs (paper)](https://arxiv.org/abs/2305.15334)

**Constrained decoding and structured generation**

- [Efficient Guided Generation for Large Language Models (paper)](https://arxiv.org/abs/2307.09702): the idea of masking the tokens that would break a format (read only for the concept; the `outlines` package itself is not used)
- [Hugging Face: text generation strategies](https://huggingface.co/docs/transformers/generation_strategies): logits, greedy decoding and sampling

**Tokenization and the model**

- [Neural Machine Translation of Rare Words with Subword Units (BPE paper)](https://arxiv.org/abs/1508.07909)
- [Language Models are Unsupervised Multitask Learners (GPT-2, byte-level BPE)](https://cdn.openai.com/better-language-models/language_models_are_unsupervised_multitask_learners.pdf)
- [Hugging Face: summary of the tokenizers](https://huggingface.co/docs/transformers/tokenizer_summary)
- [Qwen3 Technical Report](https://arxiv.org/abs/2505.09388)

**Model download and cache**

- [Hugging Face Hub: manage the cache](https://huggingface.co/docs/huggingface_hub/main/en/guides/manage-cache)
- [Hugging Face Hub: environment variables (`HF_HOME`)](https://huggingface.co/docs/huggingface_hub/package_reference/environment_variables)
- [uv: local path dependencies](https://docs.astral.sh/uv/concepts/projects/dependencies/)

**JSON and schemas**

- [RFC 8259: The JSON Data Interchange Format](https://www.rfc-editor.org/rfc/rfc8259)
- [Understanding JSON Schema](https://json-schema.org/understanding-json-schema)
- [Python `json` module](https://docs.python.org/3/library/json.html)
- [Python `re` module](https://docs.python.org/3/library/re.html) (number prefix validation)
- [Python `argparse` module](https://docs.python.org/3/library/argparse.html)

**Python tooling and standards**

- [NumPy documentation](https://numpy.org/doc/)
- [PEP 257: docstring conventions](https://peps.python.org/pep-0257/)
- [PEP 484: type hints](https://peps.python.org/pep-0484/) and [mypy documentation](https://mypy.readthedocs.io/)
- [flake8 documentation](https://flake8.pycqa.org/)
- [pytest documentation](https://docs.pytest.org/)

### Use of AI

An AI assistant (Claude, by Anthropic) was used during this project, for the
following tasks:

- **Understanding the subject**: explanations of function calling, of constrained
  decoding (masking logits to keep only valid tokens) and of byte-level BPE
  tokenization, and a step-by-step plan for the project.
- **Project setup**: drafting the `Makefile`, `pyproject.toml` and `uv.lock`
  configuration (local `llm_sdk` dependency, pinned `torch` / `transformers` versions,
  model download) and the skeleton of this `README.md`.
- **Code**: a first version of the `src/` modules (pydantic models, file loading,
  vocabulary handling, constrained decoder, command line interface) and of the unit
  tests, which use a fake language model so they run without the real LLM. Later
  changes were also written with the AI: regular expression support (raw strings,
  compilable regex), the two-step prompts and the other performance optimizations,
  and the result validator.
- **Debugging**: help to understand errors, such as the Makefile "missing separator"
  error caused by missing tabulations.
- **Bonus part**: the design and a first version of the own tokenizer, the nested
  arguments, the error recovery, the logits cache, the two visualization modes and
  the corresponding tests.
- **Resources**: suggestions of documentation, papers and tutorials listed above.

The AI was not used to run or measure the final results on the real model, which were
done by the author. All AI-generated code and text was reviewed, tested and adapted
by the author, who can explain every part of it.
