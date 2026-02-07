"""Model training with MLflow tracking."""

import json
from pathlib import Path

import joblib
import mlflow
import pandas as pd
from loguru import logger
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import Pipeline

from churn_prediction.config import (
    DataProcessingConfig,
    get_processing_config,
    get_settings,
)
from churn_prediction.data.processing import build_preprocessor
from churn_prediction.models.evaluate import evaluate_model
from churn_prediction.utils.io import ensure_dir, load_yaml

MODEL_MAP = {
    "xgboost": "xgboost.XGBClassifier",
    "lightgbm": "lightgbm.LGBMClassifier",
    "logistic_regression": "sklearn.linear_model.LogisticRegression",
}


def _get_model_class(model_type: str):  # noqa: ANN202
    """Dynamically import and return the model class."""
    if model_type == "xgboost":
        from xgboost import XGBClassifier

        return XGBClassifier
    elif model_type == "lightgbm":
        from lightgbm import LGBMClassifier

        return LGBMClassifier
    elif model_type == "logistic_regression":
        return LogisticRegression
    else:
        raise ValueError(f"Unknown model type: {model_type}")


def train_model(
    model_config_path: str | Path | None = None,
    data_dir: str | Path | None = None,
    output_dir: str | Path | None = None,
) -> Pipeline:
    """Train a model using config, track with MLflow, and save artifacts."""
    settings = get_settings()
    proc_config = get_processing_config()

    # Defaults
    if model_config_path is None:
        model_config_path = (
            settings.get_absolute_path("configs/model") / "xgboost.yaml"
        )
    if data_dir is None:
        data_dir = settings.get_absolute_path(settings.processed_data_path)
    if output_dir is None:
        output_dir = settings.get_absolute_path(settings.models_path)

    data_dir = Path(data_dir)
    output_dir = ensure_dir(output_dir)

    # Load model config
    model_cfg = load_yaml(model_config_path)
    model_type = model_cfg["model_type"]
    model_name = model_cfg["model_name"]
    params = model_cfg["params"]

    logger.info(f"Training {model_name} ({model_type})")

    # Load data
    train_df = pd.read_csv(data_dir / "train.csv")
    test_df = pd.read_csv(data_dir / "test.csv")

    target = proc_config.target_column
    X_train = train_df.drop(columns=[target])
    y_train = train_df[target]
    X_test = test_df.drop(columns=[target])
    y_test = test_df[target]

    # Build pipeline: preprocessor + model
    preprocessor = build_preprocessor(proc_config)
    model_class = _get_model_class(model_type)
    model = model_class(**params)

    pipeline = Pipeline([
        ("preprocessor", preprocessor),
        ("classifier", model),
    ])

    # MLflow tracking
    mlflow.set_tracking_uri(settings.mlflow_tracking_uri)
    mlflow.set_experiment(settings.mlflow_experiment_name)

    with mlflow.start_run(run_name=model_name) as run:
        # Log params
        mlflow.log_params(params)
        mlflow.log_param("model_type", model_type)

        # Train
        pipeline.fit(X_train, y_train)

        # Evaluate
        metrics = evaluate_model(pipeline, X_test, y_test)
        mlflow.log_metrics(metrics)

        # Save model locally
        model_path = output_dir / "model.pkl"
        joblib.dump(pipeline, model_path)

        # Save metrics
        metrics_path = output_dir / "metrics.json"
        with open(metrics_path, "w") as f:
            json.dump(metrics, f, indent=2)

        # Log artifacts to MLflow
        mlflow.log_artifact(str(model_path))
        mlflow.log_artifact(str(metrics_path))
        mlflow.sklearn.log_model(pipeline, "model")

        logger.info(f"Run ID: {run.info.run_id}")
        logger.info(f"Metrics: {metrics}")

    return pipeline


if __name__ == "__main__":
    train_model()
