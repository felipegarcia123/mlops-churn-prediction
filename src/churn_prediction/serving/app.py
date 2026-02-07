"""FastAPI application for churn prediction serving."""

from collections.abc import AsyncGenerator
from contextlib import asynccontextmanager
from pathlib import Path

import joblib
import pandas as pd
from fastapi import FastAPI, HTTPException
from loguru import logger
from sklearn.pipeline import Pipeline

from churn_prediction import __version__
from churn_prediction.config import get_settings
from churn_prediction.data.processing import clean_data
from churn_prediction.features.engineering import add_engineered_features
from churn_prediction.serving.schemas import (
    BatchRequest,
    BatchResponse,
    CustomerInput,
    HealthResponse,
    PredictionResponse,
)

# Global model reference
_model: Pipeline | None = None


@asynccontextmanager
async def lifespan(app: FastAPI) -> AsyncGenerator[None]:
    """Load model on startup."""
    global _model
    settings = get_settings()
    model_path = settings.get_absolute_path(settings.models_path) / "model.pkl"

    if model_path.exists():
        _model = joblib.load(model_path)
        logger.info(f"Model loaded from {model_path}")
    else:
        logger.warning(f"No model found at {model_path}. /predict will fail.")

    yield

    _model = None
    logger.info("Application shutdown")


app = FastAPI(
    title="Churn Prediction API",
    description="Predict customer churn for telecom company",
    version=__version__,
    lifespan=lifespan,
)


def _get_risk_level(probability: float) -> str:
    """Classify churn probability into risk levels."""
    if probability < 0.3:
        return "low"
    elif probability < 0.7:
        return "medium"
    return "high"


def _prepare_input(customer: CustomerInput) -> pd.DataFrame:
    """Convert a CustomerInput to a DataFrame ready for prediction."""
    data = customer.model_dump()
    df = pd.DataFrame([data])

    # Apply same cleaning as training (binary encoding, etc.)
    from churn_prediction.config import get_processing_config

    config = get_processing_config()

    binary_map = {"Yes": 1, "No": 0, "Male": 1, "Female": 0}
    for col in config.binary_features:
        if col in df.columns and df[col].dtype == object:
            df[col] = df[col].map(binary_map).fillna(df[col])

    df = add_engineered_features(df)
    return df


@app.get("/health", response_model=HealthResponse)
async def health() -> HealthResponse:
    """Health check endpoint."""
    return HealthResponse(
        status="healthy",
        model_loaded=_model is not None,
        version=__version__,
    )


@app.post("/predict", response_model=PredictionResponse)
async def predict_single(customer: CustomerInput) -> PredictionResponse:
    """Predict churn for a single customer."""
    if _model is None:
        raise HTTPException(status_code=503, detail="Model not loaded")

    df = _prepare_input(customer)

    prediction = int(_model.predict(df)[0])
    probability = float(_model.predict_proba(df)[0][1])

    return PredictionResponse(
        churn_prediction=prediction,
        churn_probability=round(probability, 4),
        risk_level=_get_risk_level(probability),
    )


@app.post("/predict/batch", response_model=BatchResponse)
async def predict_batch(request: BatchRequest) -> BatchResponse:
    """Predict churn for a batch of customers."""
    if _model is None:
        raise HTTPException(status_code=503, detail="Model not loaded")

    predictions = []
    for customer in request.customers:
        df = _prepare_input(customer)
        pred = int(_model.predict(df)[0])
        prob = float(_model.predict_proba(df)[0][1])
        predictions.append(
            PredictionResponse(
                churn_prediction=pred,
                churn_probability=round(prob, 4),
                risk_level=_get_risk_level(prob),
            )
        )

    churn_count = sum(1 for p in predictions if p.churn_prediction == 1)

    return BatchResponse(
        predictions=predictions,
        total=len(predictions),
        churn_count=churn_count,
    )
