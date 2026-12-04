PY ?= python
VENV ?= .venv

.PHONY: help install doctor bench eval train report serve test lint clean all

help:
	@echo "make install   editable install (no runtime deps)"
	@echo "make doctor    self-check every layer"
	@echo "make all       doctor + bench + eval + report"
	@echo "make bench     roofline / scheduler / speculative / prefetch"
	@echo "make eval      task fixtures with pass@k"
	@echo "make train     GRPO vs JustRL-II comparison"
	@echo "make report    write reports/pocketmoe.md"
	@echo "make serve     start the OpenAI-compatible server"
	@echo "make test      unit tests"
	@echo "make lint      ruff, if installed"

install:
	$(PY) -m pip install -e .

doctor:
	$(PY) -m pocketmoe doctor

bench:
	$(PY) -m pocketmoe bench --tokens 32

eval:
	$(PY) -m pocketmoe eval --samples 4 --out reports/eval.md

train:
	$(PY) -m pocketmoe train --iterations 250

report:
	$(PY) -m pocketmoe report --out reports/pocketmoe.md

serve:
	$(PY) -m pocketmoe serve --preset phone_3gb

all: doctor bench eval report
	@echo "artefacts in reports/"

test:
	$(PY) -m unittest discover -s tests -v

lint:
	-$(PY) -m ruff check pocketmoe

clean:
	rm -rf build dist *.egg-info .pytest_cache
	find . -name __pycache__ -type d -prune -exec rm -rf {} +
