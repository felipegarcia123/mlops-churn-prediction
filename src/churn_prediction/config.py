"""Centralized configuration using Pydantic BaseSettings + YAML overrides."""

from pathlib import Path

from pydantic import Field
from pydantic_settings import BaseSettings

from churn_prediction.utils.io import load_yaml

PROJECT_ROOT = Path(__file__).resolve().parent.parent.parent


class Settings(BaseSettings):
    """Application settings loaded from environment variables and .env file."""

    model_config = {"env_file": PROJECT_ROOT / ".env", "extra": "ignore"}

    # MLflow
    mlflow_tracking_uri: str = "http://localhost:5000"
    mlflow_experiment_name: str = "churn-prediction"

    # AWS
    aws_region: str = "us-east-1"
    s3_bucket: str = "churn-prediction-mlops"

    # Prefect
    prefect_api_url: str = "http://localhost:4200/api"

    # API
    api_host: str = "0.0.0.0"
    api_port: int = 8000
    model_stage: str = "Production"

    # Paths
    raw_data_path: str = Field(default="data/raw/telco_churn.csv")
    processed_data_path: str = Field(default="data/processed")
    features_path: str = Field(default="data/features")
    models_path: str = Field(default="models")

    def get_absolute_path(self, relative_path: str) -> Path:
        """Resolve a relative path against the project root."""
        return PROJECT_ROOT / relative_path


class DataProcessingConfig:
    """Configuration loaded from configs/data/processing.yaml."""

    def __init__(self, config_path: str | Path | None = None):
        if config_path is None:
            config_path = PROJECT_ROOT / "configs" / "data" / "processing.yaml"
        self._config = load_yaml(config_path)

    @property
    def target_column(self) -> str:
        return self._config["target"]

    @property
    def numeric_features(self) -> list[str]:
        return self._config["features"]["numeric"]

    @property
    def categorical_features(self) -> list[str]:
        return self._config["features"]["categorical"]

    @property
    def binary_features(self) -> list[str]:
        return self._config["features"]["binary"]

    @property
    def drop_columns(self) -> list[str]:
        return self._config.get("drop_columns", [])

    @property
    def test_size(self) -> float:
        return self._config.get("test_size", 0.2)

    @property
    def random_state(self) -> int:
        return self._config.get("random_state", 42)


def get_settings() -> Settings:
    """Get cached application settings."""
    return Settings()


def get_processing_config() -> DataProcessingConfig:
    """Get data processing configuration."""
    return DataProcessingConfig()
