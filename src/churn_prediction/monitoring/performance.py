"""Classification performance monitoring using Evidently."""

from pathlib import Path

import pandas as pd
from evidently import ColumnMapping
from evidently.metric_preset import ClassificationPreset
from evidently.report import Report
from loguru import logger

from churn_prediction.config import get_processing_config
from churn_prediction.utils.io import ensure_dir


def generate_performance_report(
    reference: pd.DataFrame,
    current: pd.DataFrame,
    output_dir: str | Path,
    prediction_column: str = "churn_prediction",
) -> dict:
    """Generate a classification performance report."""
    output_dir = ensure_dir(output_dir)
    config = get_processing_config()

    column_mapping = ColumnMapping(
        target=config.target_column,
        prediction=prediction_column if prediction_column in current.columns else None,
        numerical_features=config.numeric_features,
        categorical_features=config.categorical_features + config.binary_features,
    )

    report = Report(metrics=[ClassificationPreset()])

    # Only run classification report if predictions are available
    if prediction_column in current.columns and config.target_column in current.columns:
        report.run(
            reference_data=reference if prediction_column in reference.columns else None,
            current_data=current,
            column_mapping=column_mapping,
        )

        report_path = output_dir / "classification_performance.html"
        report.save_html(str(report_path))
        logger.info(f"Performance report saved to {report_path}")

        result = report.as_dict()
        return {"report_generated": True, "path": str(report_path)}

    logger.warning("Skipping performance report: predictions or target not available")
    return {"report_generated": False, "reason": "missing predictions or target column"}
