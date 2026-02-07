"""Model evaluation — metrics, confusion matrix, ROC curve."""

import json
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
from loguru import logger
from sklearn.metrics import (
    accuracy_score,
    confusion_matrix,
    f1_score,
    precision_score,
    recall_score,
    roc_auc_score,
    roc_curve,
)
from sklearn.pipeline import Pipeline

from churn_prediction.config import get_processing_config, get_settings
from churn_prediction.utils.io import ensure_dir


def evaluate_model(
    pipeline: Pipeline,
    X_test: pd.DataFrame,
    y_test: pd.Series,
) -> dict:
    """Compute classification metrics."""
    y_pred = pipeline.predict(X_test)
    y_proba = pipeline.predict_proba(X_test)[:, 1]

    metrics = {
        "accuracy": float(accuracy_score(y_test, y_pred)),
        "precision": float(precision_score(y_test, y_pred)),
        "recall": float(recall_score(y_test, y_pred)),
        "f1": float(f1_score(y_test, y_pred)),
        "roc_auc": float(roc_auc_score(y_test, y_proba)),
    }
    return metrics


def generate_evaluation_artifacts(
    pipeline: Pipeline,
    X_test: pd.DataFrame,
    y_test: pd.Series,
    output_dir: str | Path,
) -> dict:
    """Generate confusion matrix and ROC curve data for DVC plots."""
    output_dir = ensure_dir(output_dir)

    y_pred = pipeline.predict(X_test)
    y_proba = pipeline.predict_proba(X_test)[:, 1]

    # Confusion matrix
    cm = confusion_matrix(y_test, y_pred)
    cm_data = {
        "true_negative": int(cm[0][0]),
        "false_positive": int(cm[0][1]),
        "false_negative": int(cm[1][0]),
        "true_positive": int(cm[1][1]),
    }
    with open(output_dir / "confusion_matrix.json", "w") as f:
        json.dump(cm_data, f, indent=2)

    # ROC curve
    fpr, tpr, thresholds = roc_curve(y_test, y_proba)
    roc_data = [
        {"fpr": float(fp), "tpr": float(tp)}
        for fp, tp in zip(fpr, tpr)
    ]
    with open(output_dir / "roc_curve.json", "w") as f:
        json.dump(roc_data, f, indent=2)

    logger.info(f"Evaluation artifacts saved to {output_dir}")
    return cm_data


def run_evaluation(
    model_path: str | Path | None = None,
    data_dir: str | Path | None = None,
    output_dir: str | Path | None = None,
) -> dict:
    """Load a saved model and run full evaluation."""
    settings = get_settings()
    proc_config = get_processing_config()

    if model_path is None:
        model_path = settings.get_absolute_path(settings.models_path) / "model.pkl"
    if data_dir is None:
        data_dir = settings.get_absolute_path(settings.processed_data_path)
    if output_dir is None:
        output_dir = settings.get_absolute_path(settings.models_path)

    data_dir = Path(data_dir)

    # Load
    pipeline = joblib.load(model_path)
    test_df = pd.read_csv(data_dir / "test.csv")

    target = proc_config.target_column
    X_test = test_df.drop(columns=[target])
    y_test = test_df[target]

    # Metrics
    metrics = evaluate_model(pipeline, X_test, y_test)
    logger.info(f"Evaluation metrics: {metrics}")

    # Artifacts
    generate_evaluation_artifacts(pipeline, X_test, y_test, output_dir)

    return metrics


if __name__ == "__main__":
    run_evaluation()
