"""Data processing — cleaning, preprocessing, and splitting."""

from pathlib import Path

import numpy as np
import pandas as pd
from loguru import logger
from sklearn.compose import ColumnTransformer
from sklearn.model_selection import train_test_split
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import LabelEncoder, OneHotEncoder, StandardScaler

from churn_prediction.config import DataProcessingConfig, get_processing_config, get_settings
from churn_prediction.data.ingestion import load_csv
from churn_prediction.data.validation import validate_quality, validate_schema
from churn_prediction.features.engineering import add_engineered_features
from churn_prediction.utils.io import ensure_dir


def clean_data(df: pd.DataFrame, config: DataProcessingConfig) -> pd.DataFrame:
    """Clean raw data: fix types, handle missing values, encode target."""
    df = df.copy()

    # TotalCharges has spaces for new customers — convert to numeric
    df["TotalCharges"] = pd.to_numeric(df["TotalCharges"], errors="coerce")

    # Fill missing TotalCharges with 0 (new customers with tenure=0)
    df["TotalCharges"] = df["TotalCharges"].fillna(0.0)

    # Encode binary target
    df["Churn"] = df["Churn"].map({"Yes": 1, "No": 0})

    # Encode binary features
    binary_map = {"Yes": 1, "No": 0, "Male": 1, "Female": 0}
    for col in config.binary_features:
        if df[col].dtype == object:
            df[col] = df[col].map(binary_map).fillna(df[col])

    # Drop unnecessary columns
    df = df.drop(columns=config.drop_columns, errors="ignore")

    logger.info(f"Cleaned data: {df.shape}")
    return df


def build_preprocessor(config: DataProcessingConfig) -> ColumnTransformer:
    """Build a sklearn ColumnTransformer for numeric and categorical features."""
    numeric_pipeline = Pipeline([
        ("scaler", StandardScaler()),
    ])

    categorical_pipeline = Pipeline([
        ("encoder", OneHotEncoder(handle_unknown="ignore", sparse_output=False)),
    ])

    preprocessor = ColumnTransformer(
        transformers=[
            ("num", numeric_pipeline, config.numeric_features),
            ("cat", categorical_pipeline, config.categorical_features),
        ],
        remainder="passthrough",
    )
    return preprocessor


def split_data(
    df: pd.DataFrame,
    config: DataProcessingConfig,
) -> tuple[pd.DataFrame, pd.DataFrame, pd.Series, pd.Series]:
    """Stratified train/test split."""
    target = config.target_column
    X = df.drop(columns=[target])
    y = df[target]

    X_train, X_test, y_train, y_test = train_test_split(
        X,
        y,
        test_size=config.test_size,
        random_state=config.random_state,
        stratify=y,
    )

    logger.info(
        f"Split: train={len(X_train)}, test={len(X_test)}, "
        f"churn_rate_train={y_train.mean():.3f}, churn_rate_test={y_test.mean():.3f}"
    )
    return X_train, X_test, y_train, y_test


def run_processing_pipeline(
    raw_path: str | Path | None = None,
    output_dir: str | Path | None = None,
) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Run the full processing pipeline: load → validate → clean → features → split → save."""
    settings = get_settings()
    config = get_processing_config()

    if raw_path is None:
        raw_path = settings.get_absolute_path(settings.raw_data_path)
    if output_dir is None:
        output_dir = settings.get_absolute_path(settings.processed_data_path)

    # Load
    df = load_csv(raw_path)

    # Validate
    assert validate_schema(df), "Schema validation failed"
    validate_quality(df)

    # Clean
    df = clean_data(df, config)

    # Feature engineering
    df = add_engineered_features(df)

    # Split
    X_train, X_test, y_train, y_test = split_data(df, config)

    # Combine for saving
    train_df = X_train.copy()
    train_df[config.target_column] = y_train
    test_df = X_test.copy()
    test_df[config.target_column] = y_test

    # Save
    output_dir = ensure_dir(output_dir)
    train_df.to_csv(output_dir / "train.csv", index=False)
    test_df.to_csv(output_dir / "test.csv", index=False)
    logger.info(f"Saved processed data to {output_dir}")

    return train_df, test_df


if __name__ == "__main__":
    run_processing_pipeline()
