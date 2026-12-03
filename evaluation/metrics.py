
EXPECTED_FEATURES = {
    "normal": set(),
    "mild_numerical": {"MonthlyCharges"},
    "severe_numerical": {"MonthlyCharges"},
    "categorical": {"Contract"},
    "mixed": {"MonthlyCharges", "tenure", "Contract"},
    "unseen_category": {"PaymentMethod"},
    "performance_degradation": set(),
    "corrupted_data": set(),
    "missing_column": set()
}

DRIFT_SCENARIOS = {
    "mild_numerical",
    "severe_numerical",
    "categorical",
    "mixed"
}

QUALITY_SCENARIOS = {
    "corrupted_data",
    "missing_column"
}


def safe_divide(numerator, denominator):
    return numerator / denominator if denominator else None


def extract_feature_results(data_drift):
    if not data_drift:
        return []

    for value in data_drift.values():
        if isinstance(value, list) and value:
            if all(
                isinstance(item, dict)
                and "feature" in item
                and "drift_detected" in item
                for item in value
            ):
                return value

    raise ValueError(
        "Could not identify feature-level drift results."
    )


def evaluate_run(report, scenario, latency_ms):
    expected = EXPECTED_FEATURES[scenario]

    processing_status = report["processing_status"]
    blocked = processing_status == "blocked"

    data_drift = report["data_drift"]
    prediction_drift = report["prediction_drift"]
    quality = report["data_quality"]
    performance = report["performance"]

    feature_results = extract_feature_results(data_drift)

    detected = {
        item["feature"]
        for item in feature_results
        if item["drift_detected"]
    }

    evaluated_features = {
        item["feature"]
        for item in feature_results
    }

    issues = quality.get("issues", [])

    unseen_detected = any(
        issue.get("feature") == "PaymentMethod"
        and issue.get("issue_type") == "unseen_categories"
        for issue in issues
    )

    prediction_detected = prediction_drift.get(
        "drift_detected", False
    )

    performance_detected = performance.get(
        "status"
    ) in {"warning", "critical"}

    quality_detected = quality.get(
        "status"
    ) in {"warning", "critical"}

    any_detection = bool(
        detected
        or prediction_detected
        or performance_detected
        or quality_detected
        or blocked
        or report.get("alerts")
    )

    if scenario == "normal":
        passed = not any_detection

    elif scenario in DRIFT_SCENARIOS:
        passed = not blocked and expected.issubset(detected)

    elif scenario == "unseen_category":
        passed = unseen_detected

    elif scenario == "performance_degradation":
        passed = not blocked and performance_detected

    elif scenario in QUALITY_SCENARIOS:
        passed = blocked and quality_detected

    else:
        raise ValueError(f"Unknown scenario: {scenario}")

    # Feature-level metrics are calculated only for
    # normal and deliberately shifted feature batches.
    feature_evaluation = (
        scenario in DRIFT_SCENARIOS
        or scenario == "normal"
    ) and not blocked

    tp = fp = fn = tn = None

    if feature_evaluation:
        tp = len(expected & detected)
        fp = len(detected - expected)
        fn = len(expected - detected)
        tn = len(evaluated_features - expected - detected)

    return {
        "run_id": report["run_id"],
        "scenario": scenario,
        "batch_size": report["batch_size"],
        "passed": bool(passed),
        "processing_status": processing_status,
        "overall_status": report["overall_status"],
        "expected_features": sorted(expected),
        "detected_features": sorted(detected),
        "missed_features": sorted(expected - detected)
            if feature_evaluation else [],
        "unexpected_features": sorted(detected - expected)
            if feature_evaluation else [],
        "feature_evaluation": feature_evaluation,
        "true_positives": tp,
        "false_positives": fp,
        "false_negatives": fn,
        "true_negatives": tn,
        "prediction_drift_detected": prediction_detected,
        "prediction_psi": prediction_drift.get("psi"),
        "performance_status": performance.get("status"),
        "quality_status": quality.get("status"),
        "unseen_category_detected": unseen_detected,
        "false_alarm": any_detection if scenario == "normal" else None,
        "total_alerts": report["alert_summary"]["total_alerts"],
        "critical_alerts": report["alert_summary"]["critical_alerts"],
        "latency_ms": round(latency_ms, 3),
        "error": None
    }


def calculate_feature_metrics(rows):
    eligible = [
        row for row in rows
        if row.get("feature_evaluation")
        and not row.get("error")
    ]

    tp = sum(row["true_positives"] for row in eligible)
    fp = sum(row["false_positives"] for row in eligible)
    fn = sum(row["false_negatives"] for row in eligible)
    tn = sum(row["true_negatives"] for row in eligible)

    return {
        "evaluated_runs": len(eligible),
        "true_positives": tp,
        "false_positives": fp,
        "false_negatives": fn,
        "true_negatives": tn,
        "precision": safe_divide(tp, tp + fp),
        "recall": safe_divide(tp, tp + fn),
        "f1_score": safe_divide(2 * tp, 2 * tp + fp + fn),
        "false_positive_rate": safe_divide(fp, fp + tn),
        "accuracy": safe_divide(tp + tn, tp + fp + fn + tn)
    }
