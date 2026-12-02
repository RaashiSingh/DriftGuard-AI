from datetime import datetime, timezone

import numpy as np
import pandas as pd

from monitoring.statistics import (
    calculate_numerical_psi,
    calculate_categorical_psi,
    calculate_ks_test,
    calculate_chi_square,
    benjamini_hochberg,
    classify_severity
)


class DriftDetector:

    def __init__(
        self,
        baseline,
        reference_df,
        alpha=0.05,
        warning_threshold=0.10,
        critical_threshold=0.25
    ):

        self.baseline = baseline
        self.reference_df = reference_df

        self.alpha = alpha
        self.warning_threshold = warning_threshold
        self.critical_threshold = critical_threshold

        self.numerical_features = baseline[
            "numerical_features"
        ]

        self.categorical_features = baseline[
            "categorical_features"
        ]

        self.features = (
            self.numerical_features
            + self.categorical_features
        )

    def validate_data(self, current_df):

        if current_df.empty:
            raise ValueError("Production dataset is empty.")

        missing_columns = [
            feature
            for feature in self.features
            if feature not in current_df.columns
        ]

        if missing_columns:
            raise ValueError(
                f"Missing features: {missing_columns}"
            )

    def detect_numerical_drift(self, feature, current_df):

        reference = self.reference_df[feature]
        current = current_df[feature]

        profile = self.baseline[
            "feature_profiles"
        ][feature]

        psi = calculate_numerical_psi(
            current,
            profile
        )

        ks_result = calculate_ks_test(
            reference,
            current
        )

        return {
            "feature": feature,
            "feature_type": "numerical",
            "test": "KS",
            "statistic": ks_result["statistic"],
            "p_value": ks_result["p_value"],
            "test_reliable": True,
            "psi": psi,
            "reference_missing_rate": float(
                reference.isna().mean()
            ),
            "current_missing_rate": float(
                current.isna().mean()
            )
        }

    def detect_categorical_drift(self, feature, current_df):

        reference = self.reference_df[feature]
        current = current_df[feature]

        psi = calculate_categorical_psi(
            reference,
            current
        )

        chi_result = calculate_chi_square(
            reference,
            current
        )

        reference_categories = set(
            reference.dropna().astype(str)
        )

        current_categories = set(
            current.dropna().astype(str)
        )

        new_categories = sorted(
            current_categories - reference_categories
        )

        return {
            "feature": feature,
            "feature_type": "categorical",
            "test": "Chi-square",
            "statistic": chi_result["statistic"],
            "p_value": chi_result["p_value"],
            "test_reliable": chi_result["reliable"],
            "psi": psi,
            "new_categories": new_categories,
            "reference_missing_rate": float(
                reference.isna().mean()
            ),
            "current_missing_rate": float(
                current.isna().mean()
            )
        }

    def detect_data_drift(self, current_df):

        self.validate_data(current_df)

        results = []

        for feature in self.numerical_features:

            results.append(
                self.detect_numerical_drift(
                    feature,
                    current_df
                )
            )

        for feature in self.categorical_features:

            results.append(
                self.detect_categorical_drift(
                    feature,
                    current_df
                )
            )

        adjusted_p_values = benjamini_hochberg([
            result["p_value"]
            for result in results
        ])

        for result, adjusted_p in zip(
            results,
            adjusted_p_values
        ):

            result["adjusted_p_value"] = float(
                adjusted_p
            )

            severity = classify_severity(
                result["psi"],
                self.warning_threshold,
                self.critical_threshold
            )

            significant = bool(
                adjusted_p < self.alpha
                and result["test_reliable"]
            )

            result["statistically_significant"] = (
                significant
            )

            result["severity"] = severity

            result["drift_detected"] = bool(
                severity != "stable"
                or significant
            )

            if significant and severity == "stable":
                result["severity"] = "warning"

        results.sort(
            key=lambda item: item["psi"],
            reverse=True
        )

        drifted_features = [
            result["feature"]
            for result in results
            if result["drift_detected"]
        ]

        critical_count = sum(
            result["severity"] == "critical"
            for result in results
        )

        warning_count = sum(
            result["severity"] == "warning"
            for result in results
        )

        stable_count = sum(
            result["severity"] == "stable"
            for result in results
        )

        if critical_count > 0:
            overall_status = "critical"
        elif warning_count > 0:
            overall_status = "warning"
        else:
            overall_status = "stable"

        return {
            "timestamp": datetime.now(
                timezone.utc
            ).isoformat(),
            "reference_samples": len(
                self.reference_df
            ),
            "current_samples": len(current_df),
            "total_features": len(self.features),
            "drifted_feature_count": len(
                drifted_features
            ),
            "drift_percentage": (
                len(drifted_features)
                / len(self.features)
                * 100
            ),
            "critical_count": critical_count,
            "warning_count": warning_count,
            "stable_count": stable_count,
            "overall_status": overall_status,
            "drifted_features": drifted_features,
            "feature_results": results
        }

    def detect_prediction_drift(
        self,
        reference_probabilities,
        current_probabilities
    ):

        reference = pd.Series(
            reference_probabilities
        )

        current = pd.Series(
            current_probabilities
        )

        psi = calculate_numerical_psi(
            current,
            self.baseline["prediction_profile"]
        )

        ks_result = calculate_ks_test(
            reference,
            current
        )

        threshold = self.baseline[
            "prediction_threshold"
        ]

        severity = classify_severity(
            psi,
            self.warning_threshold,
            self.critical_threshold
        )

        significant = bool(
            ks_result["p_value"] < self.alpha
        )

        if significant and severity == "stable":
            severity = "warning"

        reference_rate = float(
            (reference >= threshold).mean()
        )

        current_rate = float(
            (current >= threshold).mean()
        )

        return {
            "psi": psi,
            "ks_statistic": ks_result["statistic"],
            "p_value": ks_result["p_value"],
            "severity": severity,
            "drift_detected": bool(
                severity != "stable"
            ),
            "reference_mean_probability": float(
                reference.mean()
            ),
            "current_mean_probability": float(
                current.mean()
            ),
            "reference_predicted_churn_rate": (
                reference_rate
            ),
            "current_predicted_churn_rate": (
                current_rate
            ),
            "churn_rate_change": (
                current_rate - reference_rate
            )
        }
