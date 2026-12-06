# quantdesk-gap-hunter. Python repos share one venv at ../.venv (brief rule 7); CI passes VENV=.venv.
VENV ?= $(abspath ../.venv)
BIN := $(VENV)/bin
PY := $(BIN)/python
IMAGE ?= quantdesk-gap-hunter:local
CORE ?= ../quantdesk-core

.PHONY: ci bootstrap lint format typecheck test contracts doubles docker lock

ci: lint typecheck test contracts doubles

# requirements*.txt hold hashes; quantdesk-core is a git pin (no hash possible) and goes in separately from CORE_SHA.
bootstrap:
	grep -v '^quantdesk-core @' requirements-dev.txt > $(VENV)/.qd-gh-dev.txt
	uv pip install --python $(PY) --require-hashes -r $(VENV)/.qd-gh-dev.txt
	uv pip install --python $(PY) --no-deps "quantdesk-core @ git+file://$(abspath $(CORE))@$$(cat CORE_SHA)"

lint:
	$(BIN)/ruff check src scripts tests
	$(BIN)/ruff format --check src scripts tests

format:
	$(BIN)/ruff format src scripts tests
	$(BIN)/ruff check --fix src scripts tests

typecheck:
	$(BIN)/mypy

test:
	$(PY) -m pytest

contracts:
	$(PY) scripts/contracts_hash.py --check contracts

doubles:
	$(PY) scripts/check_no_test_doubles.py src/quantdesk_gap_hunter

docker:
	docker build --build-context core=$(CORE) -t $(IMAGE) .

lock:
	uv pip compile requirements.in --generate-hashes --universal --python-version 3.12 -o requirements.txt
	uv pip compile requirements-dev.in --generate-hashes --universal --python-version 3.12 -o requirements-dev.txt
