import numpy as np
import pandas as pd

from ml.train import evaluate_model


METRICS = [
    "accuracy",
    "precision",
    "recall",
    "f1_score",
    "roc_auc"
]


def monitor_performance(
    model,
    current_df,
    baseline,
    target="Churn",
    warning_drop=0.05,
    critical_drop=0.10
):
    """Monitor model performance when labels are available."""

    if target not in current_df.columns:

        return {
            "status": "unavailable",
            "labels_available": False,
            "reason": "Ground-truth labels are not available.",
            "metrics": {},
            "degraded_metrics": []
        }

    labels = pd.to_numeric(
        current_df[target],
        errors="coerce"
    )

    valid_mask = labels.isin([0, 1])

    labelled_df = current_df.loc[valid_mask].copy()

    y = labels.loc[valid_mask].astype(int)

    if len(y) < 30 or y.nunique() < 2:

        return {
            "status": "unavailable",
            "labels_available": True,
            "labelled_samples": len(y),
            "reason": "Insufficient valid labels or class diversity.",
            "metrics": {},
            "degraded_metrics": []
        }

    features = (
        baseline["numerical_features"]
        + baseline["categorical_features"]
    )

    X = labelled_df[features]

    threshold = baseline["prediction_threshold"]

    current_metrics = evaluate_model(
        model,
        X,
        y,
        threshold
    )

    reference_metrics = baseline["reference_metrics"]

    comparisons = {}

    degraded_metrics = []

    for metric in METRICS:

        reference_value = float(
            reference_metrics[metric]
        )

        current_value = float(
            current_metrics[metric]
        )

        change = current_value - reference_value

        drop = reference_value - current_value

        if drop >= critical_drop:

            severity = "critical"

        elif drop >= warning_drop:

            severity = "warning"

        else:

            severity = "stable"

        comparisons[metric] = {
            "reference": reference_value,
            "current": current_value,
            "change": float(change),
            "absolute_drop": float(drop),
            "percentage_point_change": float(
                change * 100
            ),
            "severity": severity
        }

        if severity != "stable":

            degraded_metrics.append(metric)

    severities = [
        value["severity"]
        for value in comparisons.values()
    ]

    if "critical" in severities:

        status = "critical"

    elif "warning" in severities:

        status = "warning"

    else:

        status = "stable"

    return {
        "status": status,
        "labels_available": True,
        "total_samples": len(current_df),
        "labelled_samples": len(y),
        "label_coverage": float(
            len(y) / len(current_df)
        ),
        "actual_churn_rate": float(y.mean()),
        "metrics": comparisons,
        "degraded_metrics": degraded_metrics,
        "confusion_matrix": current_metrics[
            "confusion_matrix"
        ],
        "thresholds": {
            "warning_drop": warning_drop,
            "critical_drop": critical_drop
        }
    }
