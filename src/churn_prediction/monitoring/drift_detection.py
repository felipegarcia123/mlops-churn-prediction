"""Data drift detection using Evidently."""

from pathlib import Path

import pandas as pd
from evidently import ColumnMapping
from evidently.metric_preset import DataDriftPreset
from evidently.report import Report
from evidently.test_preset import DataDriftTestPreset
from evidently.test_suite import TestSuite
from loguru import logger

from churn_prediction.config import get_processing_config
from churn_prediction.utils.io import ensure_dir


def _get_column_mapping() -> ColumnMapping:
    """Build Evidently column mapping from config."""
    config = get_processing_config()
    return ColumnMapping(
        target=config.target_column,
        numerical_features=config.numeric_features,
        categorical_features=config.categorical_features + config.binary_features,
    )


def detect_data_drift(
    reference: pd.DataFrame,
    current: pd.DataFrame,
    output_dir: str | Path,
) -> dict:
    """Generate a data drift report comparing reference and current data."""
    output_dir = ensure_dir(output_dir)
    column_mapping = _get_column_mapping()

    # Drift report
    report = Report(metrics=[DataDriftPreset()])
    report.run(reference_data=reference, current_data=current, column_mapping=column_mapping)

    report_path = output_dir / "data_drift_report.html"
    report.save_html(str(report_path))
    logger.info(f"Data drift report saved to {report_path}")

    # Drift test suite
    test_suite = TestSuite(tests=[DataDriftTestPreset()])
    test_suite.run(reference_data=reference, current_data=current, column_mapping=column_mapping)

    test_path = output_dir / "data_drift_tests.html"
    test_suite.save_html(str(test_path))

    # Extract results
    result = report.as_dict()
    drift_summary = {
        "dataset_drift": result["metrics"][0]["result"].get("dataset_drift", False),
        "drift_share": result["metrics"][0]["result"].get("share_of_drifted_columns", 0),
        "n_drifted_columns": result["metrics"][0]["result"].get("number_of_drifted_columns", 0),
        "n_columns": result["metrics"][0]["result"].get("number_of_columns", 0),
    }

    logger.info(f"Drift detection: {drift_summary}")
    return drift_summary
