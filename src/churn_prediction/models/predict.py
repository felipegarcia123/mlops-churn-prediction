"""Prediction utilities — load model and predict."""

from pathlib import Path

import joblib
import pandas as pd
from loguru import logger
from sklearn.pipeline import Pipeline

from churn_prediction.config import get_settings


def load_model(model_path: str | Path | None = None) -> Pipeline:
    """Load a trained model pipeline from disk."""
    if model_path is None:
        settings = get_settings()
        model_path = settings.get_absolute_path(settings.models_path) / "model.pkl"
    model_path = Path(model_path)
    pipeline = joblib.load(model_path)
    logger.info(f"Loaded model from {model_path}")
    return pipeline


def predict(pipeline: Pipeline, X: pd.DataFrame) -> dict:
    """Generate predictions and probabilities."""
    predictions = pipeline.predict(X)
    probabilities = pipeline.predict_proba(X)[:, 1]
    return {
        "predictions": predictions.tolist(),
        "probabilities": probabilities.tolist(),
    }
