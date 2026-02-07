"""Alert system for monitoring results."""

from enum import Enum

from loguru import logger


class Severity(str, Enum):
    INFO = "info"
    WARNING = "warning"
    CRITICAL = "critical"


class Alert:
    """Represents a monitoring alert."""

    def __init__(self, severity: Severity, message: str, action: str):
        self.severity = severity
        self.message = message
        self.action = action


def check_and_alert(drift_results: dict, performance_results: dict) -> list[Alert]:
    """Evaluate monitoring results and generate alerts."""
    alerts: list[Alert] = []

    # Check drift
    if drift_results.get("dataset_drift"):
        drift_share = drift_results.get("drift_share", 0)
        if drift_share > 0.5:
            alerts.append(
                Alert(
                    severity=Severity.CRITICAL,
                    message=f"Significant data drift detected: {drift_share:.0%} of features drifted",
                    action="Retrain model immediately",
                )
            )
        else:
            alerts.append(
                Alert(
                    severity=Severity.WARNING,
                    message=f"Data drift detected: {drift_share:.0%} of features drifted",
                    action="Monitor closely; consider retraining",
                )
            )
    else:
        alerts.append(
            Alert(
                severity=Severity.INFO,
                message="No significant data drift detected",
                action="No action needed",
            )
        )

    # Check performance
    if not performance_results.get("report_generated"):
        alerts.append(
            Alert(
                severity=Severity.WARNING,
                message="Performance report could not be generated",
                action="Verify prediction and target data are available",
            )
        )

    # Log all alerts
    for alert in alerts:
        log_fn = {
            Severity.INFO: logger.info,
            Severity.WARNING: logger.warning,
            Severity.CRITICAL: logger.error,
        }[alert.severity]
        log_fn(f"[{alert.severity.value.upper()}] {alert.message} → {alert.action}")

    return alerts
