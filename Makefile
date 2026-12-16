PYTHON  = uv run python
SRC     = src
MODEL   = Qwen/Qwen3-0.6B

# Folder where the LLM is downloaded (Hugging Face cache). Change it here
# or on the command line, e.g.: make install HF_HOME=/goinfre/$$USER/hf
HF_HOME =/home/faharila/goinfre
export HF_HOME

.PHONY: install model run debug clean lint lint-strict test

install:
	uv sync
	$(MAKE) model

# Download the LLM into the Hugging Face cache (done once; the SDK would
# otherwise download it at the first run).
model:
	uv run python -c "from huggingface_hub import snapshot_download; \
	print(snapshot_download('$(MODEL)'))"

run:
	$(PYTHON) -m $(SRC)

debug:
	$(PYTHON) -m pdb -m $(SRC)

clean:
	find . -type d -name "__pycache__" -not -path "./.venv/*" -exec rm -rf {} +
	rm -rf .mypy_cache .pytest_cache .ruff_cache
	rm -rf data/output

lint:
	uv run flake8 . --exclude .venv,llm_sdk
	uv run mypy . --warn-return-any --warn-unused-ignores --ignore-missing-imports --disallow-untyped-defs --check-untyped-defs --exclude '(\.venv|llm_sdk)/'

lint-strict:
	uv run flake8 . --exclude .venv,llm_sdk
	uv run mypy . --strict --exclude '(\.venv|llm_sdk)/'

test:
	uv run pytest -q
