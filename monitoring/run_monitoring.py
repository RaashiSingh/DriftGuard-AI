import json
import hashlib

import joblib
import pandas as pd

from ml.preprocessing import (
    ROOT_DIR,
    load_config,
    clean_data
)

from monitoring.drift_detector import DriftDetector


def load_monitoring_resources():

    config = load_config()

    reference_dir = (
        ROOT_DIR / config["data"]["reference_dir"]
    )

    artifacts_dir = (
        ROOT_DIR / config["model"]["artifacts_dir"]
    )

    reference_path = reference_dir / "reference.csv"

    baseline_path = (
        reference_dir / "reference_baseline.json"
    )

    model_path = artifacts_dir / "model.joblib"

    with open(
        baseline_path,
        "r",
        encoding="utf-8"
    ) as file:
        baseline = json.load(file)

    model_hash = hashlib.sha256(
        model_path.read_bytes()
    ).hexdigest()

    reference_hash = hashlib.sha256(
        reference_path.read_bytes()
    ).hexdigest()

    if model_hash != baseline["model_sha256"]:
        raise ValueError(
            "Model fingerprint mismatch. "
            "Regenerate the reference baseline."
        )

    if reference_hash != baseline["reference_sha256"]:
        raise ValueError(
            "Reference fingerprint mismatch. "
            "Regenerate the reference baseline."
        )

    reference_df = clean_data(
        pd.read_csv(reference_path)
    )

    model = joblib.load(model_path)

    return config, baseline, reference_df, model


def monitor_batch(current_df):

    config, baseline, reference_df, model = (
        load_monitoring_resources()
    )

    detector = DriftDetector(
        baseline=baseline,
        reference_df=reference_df
    )

    data_drift = detector.detect_data_drift(
        current_df
    )

    features = (
        baseline["numerical_features"]
        + baseline["categorical_features"]
    )

    reference_probabilities = model.predict_proba(
        reference_df[features]
    )[:, 1]

    current_probabilities = model.predict_proba(
        current_df[features]
    )[:, 1]

    prediction_drift = (
        detector.detect_prediction_drift(
            reference_probabilities,
            current_probabilities
        )
    )

    statuses = [
        data_drift["overall_status"],
        prediction_drift["severity"]
    ]

    if "critical" in statuses:
        overall_status = "critical"
        recommendation = (
            "Investigate distribution changes and "
            "validate model performance before retraining."
        )

    elif "warning" in statuses:
        overall_status = "warning"
        recommendation = (
            "Monitor subsequent batches and "
            "investigate affected features."
        )

    else:
        overall_status = "stable"
        recommendation = (
            "Continue routine monitoring."
        )

    return {
        "project": config["project"]["name"],
        "model_name": baseline["model_name"],
        "model_version": baseline["model_version"],
        "overall_status": overall_status,
        "data_drift": data_drift,
        "prediction_drift": prediction_drift,
        "recommendation": recommendation
    }


def print_report(report):

    data = report["data_drift"]
    prediction = report["prediction_drift"]

    print("\n1. MONITORING SUMMARY")

    print(f"Model: {report['model_name']}")

    print(
        f"Reference samples: "
        f"{data['reference_samples']}"
    )

    print(
        f"Current samples: "
        f"{data['current_samples']}"
    )

    print(
        f"Overall status: "
        f"{report['overall_status'].upper()}"
    )

    print(
        f"Drifted features: "
        f"{data['drifted_feature_count']}"
        f"/{data['total_features']}"
    )

    print(
        f"Drift percentage: "
        f"{data['drift_percentage']:.2f}%"
    )

    print(f"Critical: {data['critical_count']}")
    print(f"Warning: {data['warning_count']}")
    print(f"Stable: {data['stable_count']}")

    print("\n2. FEATURE-LEVEL DRIFT RESULTS")

    rows = []

    for result in data["feature_results"]:

        rows.append({
            "Feature": result["feature"],
            "Test": result["test"],
            "PSI": round(result["psi"], 4),
            "Adjusted p": round(
                result["adjusted_p_value"], 6
            ),
            "Severity": result["severity"].upper()
        })

    print(
        pd.DataFrame(rows).to_string(index=False)
    )

    print("\n3. PREDICTION DRIFT")

    print(f"PSI: {prediction['psi']:.4f}")

    print(
        f"KS statistic: "
        f"{prediction['ks_statistic']:.4f}"
    )

    print(
        f"P-value: "
        f"{prediction['p_value']:.6f}"
    )

    print(
        f"Severity: "
        f"{prediction['severity'].upper()}"
    )

    print(
        f"Reference predicted churn: "
        f"{prediction['reference_predicted_churn_rate']:.2%}"
    )

    print(
        f"Current predicted churn: "
        f"{prediction['current_predicted_churn_rate']:.2%}"
    )

    print("\n4. RECOMMENDATION")

    print(report["recommendation"])


def main():

    print("=" * 65)
    print("DRIFTGUARD AI - DRIFT DETECTION ENGINE")
    print("=" * 65)

    config = load_config()

    production_path = (
        ROOT_DIR
        / config["data"]["processed_dir"]
        / "production.csv"
    )

    current_df = clean_data(
        pd.read_csv(production_path)
    )

    report = monitor_batch(current_df)

    print_report(report)

    results_dir = ROOT_DIR / "results"

    results_dir.mkdir(
        parents=True,
        exist_ok=True
    )

    output_path = (
        results_dir / "initial_drift_report.json"
    )

    with open(
        output_path,
        "w",
        encoding="utf-8"
    ) as file:
        json.dump(
            report,
            file,
            indent=4,
            allow_nan=False
        )

    print("\n5. SAVED REPORT")
    print(output_path.relative_to(ROOT_DIR))

    print("\n" + "=" * 65)
    print("DRIFT DETECTION COMPLETED SUCCESSFULLY")
    print("=" * 65)


if __name__ == "__main__":
    main()
