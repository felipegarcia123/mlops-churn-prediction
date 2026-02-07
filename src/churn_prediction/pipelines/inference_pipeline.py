"""Inference pipeline orchestrated with Prefect."""

from pathlib import Path

import pandas as pd
from loguru import logger
from prefect import flow, task

from churn_prediction.config import get_processing_config, get_settings
from churn_prediction.data.processing import clean_data
from churn_prediction.features.engineering import add_engineered_features
from churn_prediction.models.predict import load_model, predict
from churn_prediction.utils.io import ensure_dir


@task(name="load-new-data", retries=2)
def load_new_data_task(data_path: Path) -> pd.DataFrame:
    """Load new customer data for prediction."""
    df = pd.read_csv(data_path)
    logger.info(f"Loaded {len(df)} records for inference")
    return df


@task(name="preprocess-inference")
def preprocess_task(df: pd.DataFrame) -> pd.DataFrame:
    """Clean and engineer features for inference data."""
    config = get_processing_config()
    df = clean_data(df, config)
    df = add_engineered_features(df)

    # Drop target if present (inference data may or may not have it)
    target = config.target_column
    if target in df.columns:
        df = df.drop(columns=[target])

    return df


@task(name="run-predictions")
def predict_task(df: pd.DataFrame, model_path: Path | None = None) -> pd.DataFrame:
    """Load model and generate predictions."""
    pipeline = load_model(model_path)
    results = predict(pipeline, df)

    df = df.copy()
    df["churn_prediction"] = results["predictions"]
    df["churn_probability"] = results["probabilities"]

    churn_count = sum(results["predictions"])
    logger.info(f"Predictions: {churn_count}/{len(df)} predicted to churn")
    return df


@task(name="save-predictions")
def save_predictions_task(df: pd.DataFrame, output_path: Path) -> None:
    """Save predictions to CSV."""
    ensure_dir(output_path.parent)
    df.to_csv(output_path, index=False)
    logger.info(f"Saved predictions to {output_path}")


@flow(name="inference-pipeline", log_prints=True)
def inference_pipeline(
    input_path: str | None = None,
    output_path: str | None = None,
    model_path: str | None = None,
) -> pd.DataFrame:
    """Inference pipeline: load new data → preprocess → predict → save."""
    settings = get_settings()

    if input_path is None:
        input_path = settings.get_absolute_path("data/raw/new_customers.csv")
    else:
        input_path = Path(input_path)

    if output_path is None:
        output_path = settings.get_absolute_path("data/predictions/predictions.csv")
    else:
        output_path = Path(output_path)

    model_p = Path(model_path) if model_path else None

    df = load_new_data_task(input_path)
    df = preprocess_task(df)
    df = predict_task(df, model_p)
    save_predictions_task(df, output_path)

    logger.info("Inference pipeline completed")
    return df


if __name__ == "__main__":
    inference_pipeline()
