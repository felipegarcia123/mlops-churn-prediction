"""Shared test fixtures with synthetic data."""

import numpy as np
import pandas as pd
import pytest


@pytest.fixture
def raw_telco_df() -> pd.DataFrame:
    """Synthetic raw Telco churn DataFrame mimicking the Kaggle dataset."""
    np.random.seed(42)
    n = 200

    df = pd.DataFrame({
        "customerID": [f"CUST-{i:04d}" for i in range(n)],
        "gender": np.random.choice(["Male", "Female"], n),
        "SeniorCitizen": np.random.choice([0, 1], n, p=[0.84, 0.16]),
        "Partner": np.random.choice(["Yes", "No"], n),
        "Dependents": np.random.choice(["Yes", "No"], n, p=[0.3, 0.7]),
        "tenure": np.random.randint(0, 73, n),
        "PhoneService": np.random.choice(["Yes", "No"], n, p=[0.9, 0.1]),
        "MultipleLines": np.random.choice(["Yes", "No", "No phone service"], n),
        "InternetService": np.random.choice(["DSL", "Fiber optic", "No"], n),
        "OnlineSecurity": np.random.choice(["Yes", "No", "No internet service"], n),
        "OnlineBackup": np.random.choice(["Yes", "No", "No internet service"], n),
        "DeviceProtection": np.random.choice(["Yes", "No", "No internet service"], n),
        "TechSupport": np.random.choice(["Yes", "No", "No internet service"], n),
        "StreamingTV": np.random.choice(["Yes", "No", "No internet service"], n),
        "StreamingMovies": np.random.choice(["Yes", "No", "No internet service"], n),
        "Contract": np.random.choice(
            ["Month-to-month", "One year", "Two year"], n, p=[0.55, 0.21, 0.24]
        ),
        "PaperlessBilling": np.random.choice(["Yes", "No"], n),
        "PaymentMethod": np.random.choice(
            ["Electronic check", "Mailed check",
             "Bank transfer (automatic)", "Credit card (automatic)"],
            n,
        ),
        "MonthlyCharges": np.round(np.random.uniform(18.0, 120.0, n), 2),
        "TotalCharges": None,  # Will compute below
        "Churn": np.random.choice(["Yes", "No"], n, p=[0.265, 0.735]),
    })

    # Compute TotalCharges with some realistic values
    df["TotalCharges"] = np.round(df["MonthlyCharges"] * df["tenure"], 2).astype(str)
    # Add a few blank TotalCharges (like real data)
    blank_indices = df[df["tenure"] == 0].index[:3]
    df.loc[blank_indices, "TotalCharges"] = " "

    return df


@pytest.fixture
def cleaned_df(raw_telco_df: pd.DataFrame) -> pd.DataFrame:
    """Cleaned DataFrame (after processing)."""
    from churn_prediction.config import DataProcessingConfig
    from churn_prediction.data.processing import clean_data

    config = DataProcessingConfig(
        config_path=None  # Uses default
    )
    return clean_data(raw_telco_df, config)


@pytest.fixture
def sample_customer_data() -> dict:
    """Sample customer input for API testing."""
    return {
        "gender": "Male",
        "SeniorCitizen": 0,
        "Partner": "Yes",
        "Dependents": "No",
        "tenure": 12,
        "PhoneService": "Yes",
        "MultipleLines": "No",
        "InternetService": "Fiber optic",
        "OnlineSecurity": "No",
        "OnlineBackup": "Yes",
        "DeviceProtection": "No",
        "TechSupport": "No",
        "StreamingTV": "No",
        "StreamingMovies": "No",
        "Contract": "Month-to-month",
        "PaperlessBilling": "Yes",
        "PaymentMethod": "Electronic check",
        "MonthlyCharges": 70.35,
        "TotalCharges": 844.20,
    }
