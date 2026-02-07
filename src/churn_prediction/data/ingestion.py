"""Data ingestion module — load data from CSV or S3."""

from pathlib import Path

import pandas as pd
from loguru import logger


def load_csv(path: str | Path) -> pd.DataFrame:
    """Load a CSV file into a DataFrame."""
    path = Path(path)
    if not path.exists():
        raise FileNotFoundError(f"Data file not found: {path}")
    df = pd.read_csv(path)
    logger.info(f"Loaded {len(df)} rows from {path}")
    return df


def load_from_s3(bucket: str, key: str) -> pd.DataFrame:
    """Load a CSV file from S3."""
    import boto3

    s3 = boto3.client("s3")
    obj = s3.get_object(Bucket=bucket, Key=key)
    df = pd.read_csv(obj["Body"])
    logger.info(f"Loaded {len(df)} rows from s3://{bucket}/{key}")
    return df
