.PHONY: install test run-api pull-nemo clean lint

PYTHON := python3
VENV := /home/nvidia/.venv
PIP := $(VENV)/bin/pip
PYTEST := $(VENV)/bin/pytest
UVICORN := $(VENV)/bin/uvicorn

install:
	$(PIP) install -r requirements.txt
	$(PIP) install -e .

test:
	$(PYTEST) tests/ -v

test-unit:
	$(PYTEST) tests/ -v -m "not integration and not slow"

test-integration:
	$(PYTEST) tests/ -v -m integration

run-api:
	$(UVICORN) ecostral.api.main:app --host 0.0.0.0 --port 8000 --reload

run-jupyter:
	$(VENV)/bin/jupyter lab --ip=0.0.0.0 --port=8888 --no-browser --allow-root

pull-nemo:
	bash scripts/pull_nemo_docker.sh

verify-secrets:
	$(PYTHON) -c "from ecostral.config import SECRETS; print('Mistral key:', SECRETS.mistral_api_key[:4] + '****'); print('W&B key:', SECRETS.wandb_api_key[:8] + '****')"

verify-hardware:
	$(PYTHON) -c "from ecostral.hardware.profiler import HardwareProfiler; p=HardwareProfiler(); s=p.collect(); [print(f'GPU {g.index}: {g.name}, {g.total_memory_gb:.1f}GiB, FP8={g.supports_fp8}') for g in s.gpus]; p.close()"

clean:
	find . -type d -name __pycache__ -exec rm -rf {} + 2>/dev/null || true
	find . -name "*.pyc" -delete 2>/dev/null || true
	rm -rf dist/ build/ *.egg-info/ .pytest_cache/ .coverage htmlcov/

lint:
	$(VENV)/bin/ruff check ecostral/ tests/ || true
