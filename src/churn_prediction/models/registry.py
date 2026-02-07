"""MLflow Model Registry — promote models between stages."""

import mlflow
from loguru import logger
from mlflow.tracking import MlflowClient

from churn_prediction.config import get_settings

REGISTERED_MODEL_NAME = "churn-prediction-model"


def register_model(run_id: str, model_name: str = REGISTERED_MODEL_NAME) -> str:
    """Register a model from an MLflow run."""
    settings = get_settings()
    mlflow.set_tracking_uri(settings.mlflow_tracking_uri)

    model_uri = f"runs:/{run_id}/model"
    result = mlflow.register_model(model_uri, model_name)
    logger.info(f"Registered model: {model_name} version {result.version}")
    return result.version


def promote_model(
    model_name: str = REGISTERED_MODEL_NAME,
    version: str | None = None,
    stage: str = "Production",
) -> None:
    """Promote a model version to a stage (Staging/Production)."""
    settings = get_settings()
    client = MlflowClient(tracking_uri=settings.mlflow_tracking_uri)

    if version is None:
        # Get the latest version
        versions = client.get_latest_versions(model_name)
        if not versions:
            raise ValueError(f"No versions found for model {model_name}")
        version = versions[0].version

    client.transition_model_version_stage(
        name=model_name,
        version=version,
        stage=stage,
    )
    logger.info(f"Promoted {model_name} v{version} to {stage}")


def load_production_model(model_name: str = REGISTERED_MODEL_NAME):  # noqa: ANN201
    """Load the production model from MLflow registry."""
    settings = get_settings()
    mlflow.set_tracking_uri(settings.mlflow_tracking_uri)

    model_uri = f"models:/{model_name}/Production"
    model = mlflow.sklearn.load_model(model_uri)
    logger.info(f"Loaded production model: {model_name}")
    return model
