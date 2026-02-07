"""Training pipeline orchestrated with Prefect."""

from pathlib import Path

import pandas as pd
from loguru import logger
from prefect import flow, task

from churn_prediction.config import get_processing_config, get_settings
from churn_prediction.data.ingestion import load_csv
from churn_prediction.data.processing import build_preprocessor, clean_data, split_data
from churn_prediction.data.validation import validate_quality, validate_schema
from churn_prediction.features.engineering import add_engineered_features
from churn_prediction.models.evaluate import evaluate_model, generate_evaluation_artifacts
from churn_prediction.models.train import train_model
from churn_prediction.utils.io import ensure_dir


@task(name="load-data", retries=2)
def load_data_task(raw_path: Path) -> pd.DataFrame:
    """Load raw data from CSV."""
    return load_csv(raw_path)


@task(name="validate-data")
def validate_data_task(df: pd.DataFrame) -> pd.DataFrame:
    """Validate data schema and quality."""
    assert validate_schema(df), "Schema validation failed"
    report = validate_quality(df)
    logger.info(f"Validation passed: {report['total_rows']} rows")
    return df


@task(name="clean-data")
def clean_data_task(df: pd.DataFrame) -> pd.DataFrame:
    """Clean and preprocess raw data."""
    config = get_processing_config()
    return clean_data(df, config)


@task(name="engineer-features")
def engineer_features_task(df: pd.DataFrame) -> pd.DataFrame:
    """Add engineered features."""
    return add_engineered_features(df)


@task(name="split-data")
def split_data_task(
    df: pd.DataFrame,
) -> tuple[pd.DataFrame, pd.DataFrame, pd.Series, pd.Series]:
    """Stratified train/test split."""
    config = get_processing_config()
    return split_data(df, config)


@task(name="save-processed")
def save_processed_task(
    X_train: pd.DataFrame,
    X_test: pd.DataFrame,
    y_train: pd.Series,
    y_test: pd.Series,
    output_dir: Path,
) -> None:
    """Save processed train/test splits."""
    config = get_processing_config()
    output_dir = ensure_dir(output_dir)

    train_df = X_train.copy()
    train_df[config.target_column] = y_train
    test_df = X_test.copy()
    test_df[config.target_column] = y_test

    train_df.to_csv(output_dir / "train.csv", index=False)
    test_df.to_csv(output_dir / "test.csv", index=False)
    logger.info(f"Saved processed data to {output_dir}")


@task(name="train-model")
def train_model_task(model_config_path: Path | None = None) -> None:
    """Train model with MLflow tracking."""
    train_model(model_config_path=model_config_path)


@flow(name="training-pipeline", log_prints=True)
def training_pipeline(
    model_config: str | None = None,
) -> None:
    """End-to-end training pipeline: load → validate → clean → features → split → train."""
    settings = get_settings()

    raw_path = settings.get_absolute_path(settings.raw_data_path)
    output_dir = settings.get_absolute_path(settings.processed_data_path)

    # Data preparation
    df = load_data_task(raw_path)
    df = validate_data_task(df)
    df = clean_data_task(df)
    df = engineer_features_task(df)

    # Split and save
    X_train, X_test, y_train, y_test = split_data_task(df)
    save_processed_task(X_train, X_test, y_train, y_test, output_dir)

    # Train
    model_config_path = None
    if model_config:
        model_config_path = settings.get_absolute_path(f"configs/model/{model_config}.yaml")

    train_model_task(model_config_path=model_config_path)

    logger.info("Training pipeline completed successfully")


if __name__ == "__main__":
    training_pipeline()
