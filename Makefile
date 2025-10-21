SHELL := /bin/bash

# --- Defaults (override on the command line) ---
OPENAI_MODEL     ?= gpt-4o
ANTHROPIC_MODEL  ?= claude-3-haiku-20240307
HF_MODEL         ?= Qwen/Qwen2.5-1.5B-Instruct

SCHEMA           ?= configs/schema/prime_16_fields.schema.json
GOLD_DIR         ?= data/gold

# Latest run dir if RUN_DIR not provided
RUN_DIR          ?= $(shell ls -dt outputs/runs/* 2>/dev/null | head -1)

PY               ?= python

define LOAD_ENV
if [ -f .env ]; then set -a; source ./.env; set +a; fi
endef

.PHONY: help
help:
	@echo "Targets:"
	@echo "  make setup                  # install pip + requirements"
	@echo "  make run                    # run pipeline (legacy: src.pipeline.run)"
	@echo "  make eval                   # evaluate pipeline (legacy: src.evaluation.evaluate)"
	@echo "  make figs                   # generate figures"
	@echo "  make lint                   # lint codebase"
	@echo "  make format                 # format codebase"
	@echo "  make bench-run              # run all adapters and save outputs"
	@echo "  make validate               # validate last run (or pass RUN_DIR=...)"
	@echo "  make score                  # alias for validate"
	@echo "  make all                    # bench-run + validate"
	@echo "  make env                    # check if API keys are loaded"
	@echo "  make clean-runs             # wipe outputs/runs"

# -------------------------
# Old targets (keep them)
# -------------------------
setup:
	$(PY) -m pip install -U pip
	pip install -r requirements.txt

run:
	$(PY) -m src.pipeline.run --config configs/base.yaml

eval:
	$(PY) -m src.evaluation.evaluate --config configs/base.yaml

figs:
	$(PY) -m src.evaluation.make_figures --config configs/base.yaml

lint:
	$(PY) -m pip install ruff
	ruff check src

format:
	$(PY) -m pip install ruff
	ruff format src

# -------------------------
# New benchmarking targets
# -------------------------
.PHONY: env
env:
	@$(LOAD_ENV); \
	echo "OPENAI_API_KEY=$${OPENAI_API_KEY:+present}"; \
	echo "ANTHROPIC_API_KEY=$${ANTHROPIC_API_KEY:+present}"

.PHONY: bench-run
bench-run:
	@$(LOAD_ENV); \
	mkdir -p outputs/runs outputs/figures outputs/tables; \
	$(PY) scripts/run_benchmark.py \
		--openai-model "$(OPENAI_MODEL)" \
		--anthropic-model "$(ANTHROPIC_MODEL)" \
		--hf-model "$(HF_MODEL)"

.PHONY: validate
validate:
	@if [ -z "$(RUN_DIR)" ]; then \
		echo "No RUN_DIR found. Run 'make bench-run' first or pass RUN_DIR=outputs/runs/<TS>"; \
		exit 1; \
	fi
	@echo "Validating RUN_DIR=$(RUN_DIR)"
	@$(PY) scripts/eval_run.py \
		--run-dir "$(RUN_DIR)" \
		--schema "$(SCHEMA)" \
		--gold-dir "$(GOLD_DIR)" \
		--out "outputs/tables/metrics_$$(basename "$(RUN_DIR)").json"

.PHONY: score
score: validate

.PHONY: all
all: bench-run validate

.PHONY: clean-runs
clean-runs:
	rm -rf outputs/runs/*
