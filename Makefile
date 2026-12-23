.PHONY: all check-uv install re model run stream trace debug clean validate test \
	lint lint-strict compare-tokenizer

PROJECT_DIR := $(patsubst %/,%,$(dir $(abspath $(lastword $(MAKEFILE_LIST)))))
WORKDIR ?= $(PROJECT_DIR)/.venv
VENV := $(WORKDIR)/venv

export HF_HOME := $(WORKDIR)/huggingface
export HF_HUB_CACHE := $(HF_HOME)/hub
export UV_CACHE_DIR := $(WORKDIR)/uv-cache
export UV_PROJECT_ENVIRONMENT := $(VENV)
export UV_HTTP_TIMEOUT ?= 600

SRC := src
LINT_DIRS := $(SRC) tests tools
MODEL ?= Qwen/Qwen3-0.6B
ARGS ?=

UV := $(shell command -v uv 2>/dev/null || echo $(HOME)/.local/bin/uv)
PYTHON := $(UV) run python
PROGRAM_ARGS := --model $(MODEL) \
	--functions_definition data/input/functions_definition.json \
	--input data/input/function_calling_tests.json \
	--output data/output/function_calling_results.json

all: run

check-uv:
	@test -x "$(UV)" || { echo "uv not found. Install it with: pip install --user uv (or: curl -LsSf https://astral.sh/uv/install.sh | sh), then add ~/.local/bin to PATH."; exit 1; }

install: check-uv
	mkdir -p $(WORKDIR)
	$(UV) sync
	$(MAKE) --no-print-directory model

re: clean install

model: check-uv
	$(PYTHON) -c "from llm_sdk import Small_LLM_Model; print(Small_LLM_Model(model_name='$(MODEL)').get_path_to_vocab_file())"

run: check-uv
	mkdir -p data/output
	$(PYTHON) -m $(SRC) $(PROGRAM_ARGS) $(ARGS)

stream: check-uv
	mkdir -p data/output
	$(PYTHON) -m $(SRC) $(PROGRAM_ARGS) --stream --delay 0.02 $(ARGS)

trace: check-uv
	mkdir -p data/output
	$(PYTHON) -m $(SRC) $(PROGRAM_ARGS) --trace --delay 0.05 $(ARGS)

debug: check-uv
	mkdir -p data/output
	$(PYTHON) -m pdb -m $(SRC) $(PROGRAM_ARGS) $(ARGS)

validate: check-uv
	$(PYTHON) -m $(SRC).validate

test: check-uv
	$(UV) run pytest -q

compare-tokenizer: check-uv
	$(PYTHON) -m tools.compare_tokenizer --model $(MODEL)

clean:
	rm -rf $(WORKDIR) .venv .workdir data/output
	find . -type d \( -name "__pycache__" -o -name ".mypy_cache" \
		-o -name ".pytest_cache" -o -name ".ruff_cache" \) \
		-prune -exec rm -rf {} +
	find . -type f -name "*.pyc" -delete

lint: check-uv
	$(UV) run flake8 $(LINT_DIRS)
	$(UV) run mypy $(LINT_DIRS) --warn-return-any --warn-unused-ignores \
		--ignore-missing-imports --disallow-untyped-defs \
		--check-untyped-defs

lint-strict: check-uv
	$(UV) run flake8 $(LINT_DIRS)
	$(UV) run mypy $(LINT_DIRS) --strict
