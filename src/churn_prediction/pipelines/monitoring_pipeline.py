"""Monitoring pipeline orchestrated with Prefect."""

from pathlib import Path

import pandas as pd
from loguru import logger
from prefect import flow, task

from churn_prediction.config import get_settings
from churn_prediction.monitoring.alerts import check_and_alert
from churn_prediction.monitoring.drift_detection import detect_data_drift
from churn_prediction.monitoring.performance import generate_performance_report


@task(name="load-reference-data")
def load_reference_task(path: Path) -> pd.DataFrame:
    """Load reference (training) data."""
    df = pd.read_csv(path)
    logger.info(f"Loaded reference data: {len(df)} rows")
    return df


@task(name="load-current-data")
def load_current_task(path: Path) -> pd.DataFrame:
    """Load current (production) data."""
    df = pd.read_csv(path)
    logger.info(f"Loaded current data: {len(df)} rows")
    return df


@task(name="detect-drift")
def drift_task(reference: pd.DataFrame, current: pd.DataFrame, output_dir: Path) -> dict:
    """Run data drift detection."""
    return detect_data_drift(reference, current, output_dir)


@task(name="performance-report")
def performance_task(
    reference: pd.DataFrame,
    current: pd.DataFrame,
    output_dir: Path,
) -> dict:
    """Generate classification performance report."""
    return generate_performance_report(reference, current, output_dir)


@task(name="check-alerts")
def alerts_task(drift_results: dict, performance_results: dict) -> None:
    """Check results and trigger alerts if needed."""
    check_and_alert(drift_results, performance_results)


@flow(name="monitoring-pipeline", log_prints=True)
def monitoring_pipeline(
    reference_path: str | None = None,
    current_path: str | None = None,
    output_dir: str | None = None,
) -> None:
    """Monitoring pipeline: load reference → compare current → drift report → alerts."""
    settings = get_settings()

    if reference_path is None:
        reference_path = settings.get_absolute_path(settings.processed_data_path) / "train.csv"
    else:
        reference_path = Path(reference_path)

    if current_path is None:
        current_path = settings.get_absolute_path(settings.processed_data_path) / "test.csv"
    else:
        current_path = Path(current_path)

    if output_dir is None:
        out = settings.get_absolute_path("monitoring/reports")
    else:
        out = Path(output_dir)

    reference = load_reference_task(reference_path)
    current = load_current_task(current_path)

    drift_results = drift_task(reference, current, out)
    perf_results = performance_task(reference, current, out)
    alerts_task(drift_results, perf_results)

    logger.info("Monitoring pipeline completed")


if __name__ == "__main__":
    monitoring_pipeline()
