import json
import hashlib
from datetime import datetime, timezone

import joblib
import numpy as np
import pandas as pd

from ml.preprocessing import (
    ROOT_DIR,
    load_config,
    clean_data
)


def numerical_profile(series, n_bins=10):
    """Generate reference statistics for numerical data."""

    values = pd.to_numeric(
        series, errors="coerce"
    ).replace([np.inf, -np.inf], np.nan)

    valid = values.dropna().to_numpy(dtype=float)

    if len(valid) == 0:
        raise ValueError(
            f"No valid values for feature: {series.name}"
        )

    quantiles = np.unique(
        np.quantile(
            valid,
            np.linspace(0, 1, n_bins + 1)
        )
    )

    # Open-ended outer bins capture future outliers.
    internal_edges = quantiles[1:-1]

    edges = np.concatenate((
        [-np.inf],
        internal_edges,
        [np.inf]
    ))

    counts, _ = np.histogram(valid, bins=edges)

    proportions = counts / len(valid)

    return {
        "type": "numerical",
        "count": int(len(values)),
        "valid_count": int(len(valid)),
        "missing_count": int(values.isna().sum()),
        "missing_rate": float(values.isna().mean()),
        "mean": float(np.mean(valid)),
        "std": float(np.std(valid)),
        "min": float(np.min(valid)),
        "max": float(np.max(valid)),
        "median": float(np.median(valid)),
        "q1": float(np.quantile(valid, 0.25)),
        "q3": float(np.quantile(valid, 0.75)),
        "bin_edges": [
            "-inf" if np.isneginf(edge)
            else "inf" if np.isposinf(edge)
            else float(edge)
            for edge in edges
        ],
        "bin_counts": counts.tolist(),
        "bin_proportions": proportions.tolist()
    }


def categorical_profile(series):
    """Generate reference statistics for categorical data."""

    values = series.dropna().astype(str)

    counts = values.value_counts().sort_index()

    total = len(values)

    return {
        "type": "categorical",
        "count": int(len(series)),
        "valid_count": int(total),
        "missing_count": int(series.isna().sum()),
        "missing_rate": float(series.isna().mean()),
        "unique_categories": int(values.nunique()),
        "categories": counts.index.tolist(),
        "category_counts": {
            str(category): int(count)
            for category, count in counts.items()
        },
        "category_proportions": {
            str(category): float(count / total)
            for category, count in counts.items()
        }
    }


def build_reference_baseline(config):
    """Build the complete monitoring reference baseline."""

    reference_path = (
        ROOT_DIR
        / config["data"]["reference_dir"]
        / "reference.csv"
    )

    artifacts_dir = (
        ROOT_DIR / config["model"]["artifacts_dir"]
    )

    model_path = artifacts_dir / "model.joblib"

    metadata_path = (
        artifacts_dir / "model_metadata.json"
    )

    reference_df = clean_data(
        pd.read_csv(reference_path)
    )

    model = joblib.load(model_path)

    with open(
        metadata_path, "r", encoding="utf-8"
    ) as file:
        metadata = json.load(file)

    numerical_features = (
        config["data"]["numerical_features"]
    )

    categorical_features = (
        config["data"]["categorical_features"]
    )

    features = (
        numerical_features + categorical_features
    )

    target = config["data"]["target"]

    n_bins = config["monitoring"]["psi_bins"]

    threshold = metadata["prediction_threshold"]

    X_reference = reference_df[features]

    feature_profiles = {}

    print("\n1. NUMERICAL FEATURE PROFILES")

    for feature in numerical_features:

        profile = numerical_profile(
            reference_df[feature],
            n_bins
        )

        feature_profiles[feature] = profile

        print(
            f"{feature}: "
            f"mean={profile['mean']:.4f}, "
            f"std={profile['std']:.4f}, "
            f"bins={len(profile['bin_counts'])}"
        )

    print("\n2. CATEGORICAL FEATURE PROFILES")

    for feature in categorical_features:

        profile = categorical_profile(
            reference_df[feature]
        )

        feature_profiles[feature] = profile

        print(
            f"{feature}: "
            f"{profile['unique_categories']} categories"
        )

    print("\n3. REFERENCE PREDICTIONS")

    probabilities = model.predict_proba(
        X_reference
    )[:, 1]

    predictions = (
        probabilities >= threshold
    ).astype(int)

    prediction_profile = numerical_profile(
        pd.Series(
            probabilities,
            name="prediction_probability"
        ),
        n_bins
    )

    predicted_churn_rate = float(
        predictions.mean()
    )

    actual_churn_rate = float(
        reference_df[target].mean()
    )

    print(f"Reference samples: {len(reference_df)}")

    print(
        f"Mean prediction probability: "
        f"{probabilities.mean():.4f}"
    )

    print(
        f"Predicted churn rate: "
        f"{predicted_churn_rate:.2%}"
    )

    print(
        f"Actual churn rate: "
        f"{actual_churn_rate:.2%}"
    )

    model_hash = hashlib.sha256(
        model_path.read_bytes()
    ).hexdigest()

    reference_hash = hashlib.sha256(
        reference_path.read_bytes()
    ).hexdigest()

    baseline = {
        "project": config["project"]["name"],
        "baseline_version": "1.0.0",
        "created_at": datetime.now(
            timezone.utc
        ).isoformat(),
        "model_name": metadata["model_name"],
        "model_version": metadata["model_version"],
        "model_sha256": model_hash,
        "reference_sha256": reference_hash,
        "reference_samples": len(reference_df),
        "feature_count": len(features),
        "numerical_features": numerical_features,
        "categorical_features": categorical_features,
        "prediction_threshold": threshold,
        "feature_profiles": feature_profiles,
        "prediction_profile": prediction_profile,
        "predicted_churn_rate": predicted_churn_rate,
        "actual_churn_rate": actual_churn_rate,
        "reference_metrics": metadata[
            "reference_metrics"
        ],
        "monitoring_config": config["monitoring"]
    }

    print("\n4. BASELINE PERFORMANCE")

    for metric in [
        "accuracy",
        "precision",
        "recall",
        "f1_score",
        "roc_auc"
    ]:
        value = baseline["reference_metrics"][metric]

        print(f"{metric}: {value:.4f}")

    return baseline


def save_baseline(baseline, config):
    """Save reference baseline to JSON."""

    reference_dir = (
        ROOT_DIR / config["data"]["reference_dir"]
    )

    reference_dir.mkdir(
        parents=True,
        exist_ok=True
    )

    output_path = (
        reference_dir / "reference_baseline.json"
    )

    with open(
        output_path, "w", encoding="utf-8"
    ) as file:
        json.dump(
            baseline,
            file,
            indent=4,
            allow_nan=False
        )

    print("\n5. SAVED BASELINE")

    print(
        output_path.relative_to(ROOT_DIR)
    )

    print(
        f"File size: "
        f"{output_path.stat().st_size / 1024:.2f} KB"
    )


def main():

    print("=" * 65)
    print("DRIFTGUARD AI - REFERENCE BASELINE")
    print("=" * 65)

    config = load_config()

    baseline = build_reference_baseline(config)

    save_baseline(baseline, config)

    print("\n6. VALIDATION")

    assert baseline["feature_count"] == len(
        baseline["feature_profiles"]
    )

    print(
        f"Features profiled: "
        f"{baseline['feature_count']}"
    )

    print("Numerical profiles generated.")
    print("Categorical profiles generated.")
    print("Prediction distribution saved.")
    print("Reference performance saved.")
    print("Model and reference fingerprints saved.")

    print("\n" + "=" * 65)
    print("REFERENCE BASELINE COMPLETED SUCCESSFULLY")
    print("=" * 65)


if __name__ == "__main__":
    main()
