from datetime import datetime, timezone
from uuid import uuid4


def generate_alerts(report):

    alerts = []

    def add_alert(
        alert_type,
        severity,
        feature,
        message,
        recommendation
    ):

        alerts.append({
            "alert_id": str(uuid4()),
            "timestamp": datetime.now(
                timezone.utc
            ).isoformat(),
            "alert_type": alert_type,
            "severity": severity,
            "feature": feature,
            "message": message,
            "recommendation": recommendation
        })

    data_drift = report.get("data_drift", {})

    for result in data_drift.get(
        "feature_results", []
    ):

        if result["drift_detected"]:

            add_alert(
                "data_drift",
                result["severity"],
                result["feature"],
                (
                    f"Distribution shift detected in "
                    f"{result['feature']}. "
                    f"PSI={result['psi']:.4f}"
                ),
                "Investigate changes in feature distribution."
            )

    prediction = report.get(
        "prediction_drift", {}
    )

    if prediction.get("drift_detected", False):

        add_alert(
            "prediction_drift",
            prediction["severity"],
            None,
            (
                "Prediction distribution changed. "
                f"PSI={prediction['psi']:.4f}"
            ),
            "Validate predictions and obtain recent labels."
        )

    performance = report.get(
        "performance", {}
    )

    for metric, values in performance.get(
        "metrics", {}
    ).items():

        if values["severity"] != "stable":

            add_alert(
                "performance_degradation",
                values["severity"],
                metric,
                (
                    f"{metric} changed by "
                    f"{values['percentage_point_change']:.2f} "
                    "percentage points."
                ),
                "Validate labels and investigate model degradation."
            )

    quality = report.get("data_quality", {})

    for issue in quality.get("issues", []):

        if issue["severity"] != "stable":

            add_alert(
                "data_quality",
                issue["severity"],
                issue["feature"],
                (
                    f"{issue['issue_type']} detected in "
                    f"{issue['feature']}. "
                    f"Affected records: {issue['count']}"
                ),
                "Inspect and correct the incoming data."
            )

    if report.get("processing_status") == "blocked":

        add_alert(
            "processing_blocked",
            "critical",
            None,
            report["processing_reason"],
            "Resolve input validation issues before retrying."
        )

    severity_order = {
        "critical": 0,
        "warning": 1,
        "stable": 2
    }

    alerts.sort(
        key=lambda alert: severity_order.get(
            alert["severity"], 3
        )
    )

    return alerts


def summarize_alerts(alerts):

    return {
        "total_alerts": len(alerts),
        "critical_alerts": sum(
            alert["severity"] == "critical"
            for alert in alerts
        ),
        "warning_alerts": sum(
            alert["severity"] == "warning"
            for alert in alerts
        )
    }
