# MLOps Churn Prediction

End-to-end MLOps pipeline for telecom customer churn prediction.

## Dataset

**Telco Customer Churn** from Kaggle — 7,043 records, binary classification.

## Stack

| Component | Tool |
|---|---|
| Experiments | MLflow |
| Data versioning | DVC + S3 |
| Orchestration | Prefect 3 |
| Training | scikit-learn, XGBoost, LightGBM |
| Serving | FastAPI + Docker |
| CI/CD | GitHub Actions |
| Monitoring | Evidently AI |
| Cloud | AWS (S3, ECR, EC2) |

## Quick Start

```bash
# Install
make install-dev

# Train model
make train

# Run API
make serve

# Run tests
make test

# Full pipeline
make dvc-repro
```

## Project Structure

```
src/churn_prediction/
├── config.py          # Centralized configuration
├── data/              # Ingestion, validation, processing
├── features/          # Feature engineering & selection
├── models/            # Training, evaluation, registry
├── pipelines/         # Prefect flows (train, inference, monitor)
├── serving/           # FastAPI application
├── monitoring/        # Evidently drift & performance
└── utils/             # Logger, I/O helpers
```

## Development

```bash
make lint        # Run ruff linter
make type-check  # Run mypy
make test-cov    # Tests with coverage
make format      # Auto-format code
```

## Docker

```bash
make docker-build   # Build all images
make docker-up      # Start services
make docker-down    # Stop services
```
