.PHONY: install install-dev lint type-check test test-cov format clean train serve mlflow prefect docker-build docker-up docker-down dvc-repro

# ── Setup ──────────────────────────────────────────────────────────
install:
	pip install -e .

install-dev:
	pip install -e ".[dev]"
	pre-commit install

# ── Code Quality ───────────────────────────────────────────────────
lint:
	ruff check src/ tests/

format:
	ruff format src/ tests/
	ruff check --fix src/ tests/

type-check:
	mypy src/churn_prediction/

# ── Tests ──────────────────────────────────────────────────────────
test:
	pytest tests/ -v

test-cov:
	pytest tests/ -v --cov=churn_prediction --cov-report=html

# ── Data & Training ───────────────────────────────────────────────
dvc-repro:
	dvc repro

train:
	python -m churn_prediction.models.train

evaluate:
	python -m churn_prediction.models.evaluate

# ── Serving ────────────────────────────────────────────────────────
serve:
	uvicorn churn_prediction.serving.app:app --host 0.0.0.0 --port 8000 --reload

# ── Infrastructure ─────────────────────────────────────────────────
mlflow:
	bash scripts/setup_mlflow.sh

prefect:
	prefect server start

# ── Docker ─────────────────────────────────────────────────────────
docker-build:
	docker compose build

docker-up:
	docker compose up -d

docker-down:
	docker compose down

# ── Pipelines ──────────────────────────────────────────────────────
pipeline-train:
	python -m churn_prediction.pipelines.training_pipeline

pipeline-inference:
	python -m churn_prediction.pipelines.inference_pipeline

pipeline-monitor:
	python -m churn_prediction.pipelines.monitoring_pipeline

# ── Cleanup ────────────────────────────────────────────────────────
clean:
	find . -type d -name __pycache__ -exec rm -rf {} +
	find . -type d -name "*.egg-info" -exec rm -rf {} +
	rm -rf .mypy_cache .pytest_cache htmlcov
