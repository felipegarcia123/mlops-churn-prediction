"""Integration tests for the FastAPI application."""

import numpy as np
import pytest
from fastapi.testclient import TestClient
from sklearn.compose import ColumnTransformer
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler

from churn_prediction.serving import app as app_module
from churn_prediction.serving.app import app


@pytest.fixture
def mock_model():
    """Create a simple mock model pipeline for testing."""
    # Build a simple pipeline that can handle our input format
    numeric_features = ["tenure", "MonthlyCharges", "TotalCharges",
                        "charge_per_month", "charge_ratio"]
    categorical_features = ["InternetService", "Contract", "PaymentMethod",
                            "MultipleLines", "OnlineSecurity", "OnlineBackup",
                            "DeviceProtection", "TechSupport", "StreamingTV",
                            "StreamingMovies", "tenure_group"]

    preprocessor = ColumnTransformer(
        transformers=[
            ("num", StandardScaler(), numeric_features),
            ("cat", OneHotEncoder(handle_unknown="ignore", sparse_output=False),
             categorical_features),
        ],
        remainder="passthrough",
    )

    # Create synthetic training data
    np.random.seed(42)
    n = 100
    import pandas as pd
    X_train = pd.DataFrame({
        "gender": np.random.choice([0, 1], n),
        "SeniorCitizen": np.random.choice([0, 1], n),
        "Partner": np.random.choice([0, 1], n),
        "Dependents": np.random.choice([0, 1], n),
        "tenure": np.random.randint(0, 73, n),
        "PhoneService": np.random.choice([0, 1], n),
        "MultipleLines": np.random.choice(["Yes", "No", "No phone service"], n),
        "InternetService": np.random.choice(["DSL", "Fiber optic", "No"], n),
        "OnlineSecurity": np.random.choice(["Yes", "No", "No internet service"], n),
        "OnlineBackup": np.random.choice(["Yes", "No", "No internet service"], n),
        "DeviceProtection": np.random.choice(["Yes", "No", "No internet service"], n),
        "TechSupport": np.random.choice(["Yes", "No", "No internet service"], n),
        "StreamingTV": np.random.choice(["Yes", "No", "No internet service"], n),
        "StreamingMovies": np.random.choice(["Yes", "No", "No internet service"], n),
        "Contract": np.random.choice(["Month-to-month", "One year", "Two year"], n),
        "PaperlessBilling": np.random.choice([0, 1], n),
        "PaymentMethod": np.random.choice(
            ["Electronic check", "Mailed check",
             "Bank transfer (automatic)", "Credit card (automatic)"], n
        ),
        "MonthlyCharges": np.round(np.random.uniform(18, 120, n), 2),
        "TotalCharges": np.round(np.random.uniform(0, 8000, n), 2),
        "charge_per_month": np.round(np.random.uniform(18, 120, n), 2),
        "charge_ratio": np.round(np.random.uniform(0, 1, n), 4),
        "num_services": np.random.randint(0, 7, n),
        "tenure_group": np.random.choice(["0-12", "13-24", "25-48", "49-72", "73+"], n),
    })
    y_train = np.random.choice([0, 1], n, p=[0.735, 0.265])

    pipeline = Pipeline([
        ("preprocessor", preprocessor),
        ("classifier", LogisticRegression(random_state=42, max_iter=1000)),
    ])
    pipeline.fit(X_train, y_train)
    return pipeline


@pytest.fixture
def client(mock_model) -> TestClient:
    """Create a test client with a mock model loaded."""
    app_module._model = mock_model
    with TestClient(app) as c:
        yield c
    app_module._model = None


class TestHealthEndpoint:
    def test_health_returns_ok(self, client: TestClient) -> None:
        response = client.get("/health")
        assert response.status_code == 200
        data = response.json()
        assert data["status"] == "healthy"
        assert data["model_loaded"] is True

    def test_health_shows_version(self, client: TestClient) -> None:
        response = client.get("/health")
        data = response.json()
        assert "version" in data


class TestPredictEndpoint:
    def test_predict_single(self, client: TestClient, sample_customer_data: dict) -> None:
        response = client.post("/predict", json=sample_customer_data)
        assert response.status_code == 200
        data = response.json()
        assert "churn_prediction" in data
        assert data["churn_prediction"] in [0, 1]
        assert "churn_probability" in data
        assert 0 <= data["churn_probability"] <= 1
        assert "risk_level" in data
        assert data["risk_level"] in ["low", "medium", "high"]

    def test_predict_batch(self, client: TestClient, sample_customer_data: dict) -> None:
        batch = {"customers": [sample_customer_data, sample_customer_data]}
        response = client.post("/predict/batch", json=batch)
        assert response.status_code == 200
        data = response.json()
        assert data["total"] == 2
        assert len(data["predictions"]) == 2
        assert "churn_count" in data


class TestPredictNoModel:
    def test_predict_without_model(self, sample_customer_data: dict) -> None:
        with TestClient(app) as client:
            app_module._model = None  # Force no model after lifespan loads
            response = client.post("/predict", json=sample_customer_data)
            assert response.status_code == 503
