"""Feature engineering — derived features for churn prediction."""

import numpy as np
import pandas as pd
from loguru import logger


def add_engineered_features(df: pd.DataFrame) -> pd.DataFrame:
    """Add derived features to the DataFrame."""
    df = df.copy()

    # Charge per month of tenure
    df["charge_per_month"] = np.where(
        df["tenure"] > 0,
        df["TotalCharges"] / df["tenure"],
        df["MonthlyCharges"],
    )

    # Tenure groups
    df["tenure_group"] = pd.cut(
        df["tenure"],
        bins=[0, 12, 24, 48, 72, np.inf],
        labels=["0-12", "13-24", "25-48", "49-72", "73+"],
        right=True,
        include_lowest=True,
    )

    # Number of services subscribed
    service_columns = [
        "PhoneService",
        "OnlineSecurity",
        "OnlineBackup",
        "DeviceProtection",
        "TechSupport",
        "StreamingTV",
        "StreamingMovies",
    ]
    existing_service_cols = [c for c in service_columns if c in df.columns]
    if existing_service_cols:
        df["num_services"] = df[existing_service_cols].apply(
            lambda row: sum(1 for v in row if v == 1 or v == "Yes"), axis=1
        )

    # Monthly charges to total charges ratio (overpaying indicator)
    df["charge_ratio"] = np.where(
        df["TotalCharges"] > 0,
        df["MonthlyCharges"] / df["TotalCharges"],
        0,
    )

    logger.info(f"Added engineered features. New shape: {df.shape}")
    return df
