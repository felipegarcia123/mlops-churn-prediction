"""Data validation — schema checks and quality assertions."""

import pandas as pd
from loguru import logger

EXPECTED_COLUMNS = [
    "customerID",
    "gender",
    "SeniorCitizen",
    "Partner",
    "Dependents",
    "tenure",
    "PhoneService",
    "MultipleLines",
    "InternetService",
    "OnlineSecurity",
    "OnlineBackup",
    "DeviceProtection",
    "TechSupport",
    "StreamingTV",
    "StreamingMovies",
    "Contract",
    "PaperlessBilling",
    "PaymentMethod",
    "MonthlyCharges",
    "TotalCharges",
    "Churn",
]


def validate_schema(df: pd.DataFrame) -> bool:
    """Validate that the DataFrame has the expected columns."""
    missing = set(EXPECTED_COLUMNS) - set(df.columns)
    if missing:
        logger.error(f"Missing columns: {missing}")
        return False
    logger.info("Schema validation passed")
    return True


def validate_quality(df: pd.DataFrame) -> dict:
    """Run quality checks and return a report."""
    report = {
        "total_rows": len(df),
        "duplicates": int(df.duplicated().sum()),
        "null_counts": df.isnull().sum().to_dict(),
        "null_pct": (df.isnull().sum() / len(df) * 100).to_dict(),
    }

    if report["duplicates"] > 0:
        logger.warning(f"Found {report['duplicates']} duplicate rows")

    total_nulls = df.isnull().sum().sum()
    if total_nulls > 0:
        logger.warning(f"Found {total_nulls} total null values")
    else:
        logger.info("No null values found")

    logger.info(f"Quality report: {report['total_rows']} rows, {report['duplicates']} duplicates")
    return report
