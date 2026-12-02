# CAOA Lite. Recipes are plain `python -m ...` calls so they work from cmd, PowerShell or sh.
PY ?= python
CONFIG ?= small

.PHONY: help install data baseline train eval report export all demo test lint ci-smoke clean

help:
	@echo "make install | data | baseline | eval | report | export | all | demo | test | lint"

install:
	$(PY) -m pip install -e ".[dev]"

data:
	$(PY) -m caoa_lite.cli gen_data config=$(CONFIG)

baseline:
	$(PY) -m caoa_lite.cli baseline config=$(CONFIG)

train eval:
	$(PY) -m caoa_lite.cli eval config=$(CONFIG)

report:
	$(PY) -m caoa_lite.cli report run=runs/latest

export:
	$(PY) -m caoa_lite.cli export run=runs/latest

# data -> train (completion, SEM, OCAM variants x seeds) -> eval -> export -> report, mirrored to runs/latest
all:
	$(PY) -m caoa_lite.cli all config=$(CONFIG)

demo:
	$(PY) -m uvicorn demo.server:app --host 127.0.0.1 --port 8000

test:
	$(PY) -m pytest

lint:
	$(PY) -m ruff check .
	$(PY) -m ruff format --check .

ci-smoke:
	$(PY) -m caoa_lite.cli all config=tiny runs_dir=runs/ci

clean:
	$(PY) -c "import shutil; [shutil.rmtree(p, ignore_errors=True) for p in ('runs', 'data/cache', '.pytest_cache', '.ruff_cache')]"
