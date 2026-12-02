from datetime import datetime, timezone
from uuid import uuid4

import numpy as np
import pandas as pd

from ml.preprocessing import clean_data

from monitoring.run_monitoring import (
    load_monitoring_resources
)

from monitoring.drift_detector import DriftDetector

from monitoring.performance import monitor_performance

from monitoring.data_quality import check_data_quality

from monitoring.alerts import (
    generate_alerts,
    summarize_alerts
)

from backend.database import save_monitoring_run


class MonitoringEngine:

    def __init__(self):

        (
            self.config,
            self.baseline,
            self.reference_df,
            self.model
        ) = load_monitoring_resources()

        self.settings = self.config["monitoring"]

        self.features = (
            self.baseline["numerical_features"]
            + self.baseline["categorical_features"]
        )

        self.target = self.config["data"]["target"]

        self.detector = DriftDetector(
            baseline=self.baseline,
            reference_df=self.reference_df,
            alpha=self.settings["significance_level"],
            warning_threshold=self.settings[
                "psi_warning_threshold"
            ],
            critical_threshold=self.settings[
                "psi_critical_threshold"
            ]
        )

        self.reference_probabilities = (
            self.model.predict_proba(
                self.reference_df[self.features]
            )[:, 1]
        )

    def run(
        self,
        current_df,
        scenario="production",
        persist=True
    ):

        current_df = current_df.copy()

        # Validate raw inputs before cleaning.
        quality = check_data_quality(
            current_df,
            self.baseline,
            missing_warning=0.01,
            missing_critical=self.settings[
                "missing_rate_threshold"
            ]
        )

        report = {
            "run_id": str(uuid4()),
            "timestamp": datetime.now(
                timezone.utc
            ).isoformat(),
            "project": self.config["project"]["name"],
            "model_name": self.baseline["model_name"],
            "model_version": self.baseline["model_version"],
            "scenario": scenario,
            "batch_size": len(current_df),
            "processing_status": "completed",
            "processing_reason": None,
            "data_quality": quality,
            "data_drift": {},
            "prediction_drift": {},
            "performance": {
                "status": "unavailable",
                "reason": "Monitoring has not been performed.",
                "metrics": {}
            }
        }

        blocking_issues = {
            "empty_batch",
            "missing_column",
            "duplicate_columns",
            "invalid_numeric_values",
            "invalid_range"
        }

        blocking = any(
            issue["issue_type"] in blocking_issues
            for issue in quality["issues"]
        )

        if len(current_df) < self.settings["min_batch_size"]:

            report["processing_status"] = "blocked"

            report["processing_reason"] = (
                "Batch size is below the configured minimum."
            )

        elif blocking:

            report["processing_status"] = "blocked"

            report["processing_reason"] = (
                "Input contains invalid data or schema errors."
            )

        else:

            for feature in self.features:

                current_df[feature] = (
                    current_df[feature]
                    .replace(r"^\s*$", np.nan, regex=True)
                )

            current_df = clean_data(current_df)

            empty_features = [
                feature
                for feature in self.features
                if current_df[feature].isna().all()
            ]

            if empty_features:

                report["processing_status"] = "blocked"

                report["processing_reason"] = (
                    f"Features contain no valid values: "
                    f"{empty_features}"
                )

            else:

                report["data_drift"] = (
                    self.detector.detect_data_drift(
                        current_df
                    )
                )

                current_probabilities = (
                    self.model.predict_proba(
                        current_df[self.features]
                    )[:, 1]
                )

                report["prediction_drift"] = (
                    self.detector.detect_prediction_drift(
                        self.reference_probabilities,
                        current_probabilities
                    )
                )

                warning_drop = self.settings[
                    "performance_drop_threshold"
                ]

                report["performance"] = (
                    monitor_performance(
                        self.model,
                        current_df,
                        self.baseline,
                        target=self.target,
                        warning_drop=warning_drop,
                        critical_drop=warning_drop * 2
                    )
                )

        statuses = [
            quality["status"],
            report["data_drift"].get(
                "overall_status", "unavailable"
            ),
            report["prediction_drift"].get(
                "severity", "unavailable"
            ),
            report["performance"]["status"]
        ]

        if (
            "critical" in statuses
            or report["processing_status"] == "blocked"
        ):

            report["overall_status"] = "critical"

            report["recommendation"] = (
                "Investigate critical alerts before relying "
                "on affected predictions."
            )

        elif "warning" in statuses:

            report["overall_status"] = "warning"

            report["recommendation"] = (
                "Investigate warning alerts and monitor "
                "subsequent batches."
            )

        else:

            report["overall_status"] = "stable"

            report["recommendation"] = (
                "Continue routine monitoring."
            )

        report["alerts"] = generate_alerts(report)

        report["alert_summary"] = summarize_alerts(
            report["alerts"]
        )

        if persist:

            save_monitoring_run(report)

        return report
