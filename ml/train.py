import json
import time
from datetime import datetime, timezone

import joblib
import pandas as pd
import sklearn

from sklearn.ensemble import RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import StratifiedKFold, cross_val_score
from sklearn.pipeline import Pipeline

from sklearn.metrics import (
    accuracy_score,
    precision_score,
    recall_score,
    f1_score,
    roc_auc_score,
    confusion_matrix,
    classification_report
)

from ml.preprocessing import (
    ROOT_DIR,
    load_config,
    clean_data,
    build_preprocessor
)


def load_datasets(config):
    """Load training and reference datasets."""

    processed_dir = ROOT_DIR / config["data"]["processed_dir"]
    reference_dir = ROOT_DIR / config["data"]["reference_dir"]

    train_df = pd.read_csv(processed_dir / "train.csv")
    reference_df = pd.read_csv(reference_dir / "reference.csv")

    train_df = clean_data(train_df)
    reference_df = clean_data(reference_df)

    target = config["data"]["target"]

    features = (
        config["data"]["numerical_features"]
        + config["data"]["categorical_features"]
    )

    X_train = train_df[features]
    y_train = train_df[target]

    X_reference = reference_df[features]
    y_reference = reference_df[target]

    return X_train, y_train, X_reference, y_reference


def build_models(config):
    """Create candidate model pipelines."""

    random_state = config["project"]["random_state"]

    logistic_params = config["model"]["logistic_regression"]
    forest_params = config["model"]["random_forest"]

    models = {
        "logistic_regression": Pipeline(
            steps=[
                ("preprocessor", build_preprocessor(config)),
                (
                    "classifier",
                    LogisticRegression(
                        random_state=random_state,
                        **logistic_params
                    )
                )
            ]
        ),

        "random_forest": Pipeline(
            steps=[
                ("preprocessor", build_preprocessor(config)),
                (
                    "classifier",
                    RandomForestClassifier(
                        random_state=random_state,
                        **forest_params
                    )
                )
            ]
        )
    }

    return models


def evaluate_model(model, X, y, threshold=0.5):
    """Calculate classification performance metrics."""

    probabilities = model.predict_proba(X)[:, 1]

    predictions = (
        probabilities >= threshold
    ).astype(int)

    metrics = {
        "accuracy": float(
            accuracy_score(y, predictions)
        ),
        "precision": float(
            precision_score(y, predictions, zero_division=0)
        ),
        "recall": float(
            recall_score(y, predictions, zero_division=0)
        ),
        "f1_score": float(
            f1_score(y, predictions, zero_division=0)
        ),
        "roc_auc": float(
            roc_auc_score(y, probabilities)
        ),
        "confusion_matrix": confusion_matrix(
            y, predictions, labels=[0, 1]
        ).tolist(),
        "classification_report": classification_report(
            y,
            predictions,
            labels=[0, 1],
            output_dict=True,
            zero_division=0
        )
    }

    return metrics


def print_metrics(metrics):
    """Display evaluation metrics."""

    print(f"Accuracy:  {metrics['accuracy']:.4f}")
    print(f"Precision: {metrics['precision']:.4f}")
    print(f"Recall:    {metrics['recall']:.4f}")
    print(f"F1-score:  {metrics['f1_score']:.4f}")
    print(f"ROC-AUC:   {metrics['roc_auc']:.4f}")

    print("\nConfusion Matrix:")

    matrix = metrics["confusion_matrix"]

    print(f"TN: {matrix[0][0]} | FP: {matrix[0][1]}")
    print(f"FN: {matrix[1][0]} | TP: {matrix[1][1]}")


def save_artifacts(model, metadata, comparison, config):
    """Save trained model and evaluation results."""

    artifacts_dir = (
        ROOT_DIR / config["model"]["artifacts_dir"]
    )

    results_dir = ROOT_DIR / "results"

    artifacts_dir.mkdir(parents=True, exist_ok=True)
    results_dir.mkdir(parents=True, exist_ok=True)

    model_path = artifacts_dir / "model.joblib"

    joblib.dump(model, model_path)

    metadata_path = artifacts_dir / "model_metadata.json"

    with open(metadata_path, "w", encoding="utf-8") as file:
        json.dump(metadata, file, indent=4)

    comparison_path = results_dir / "model_comparison.json"

    with open(comparison_path, "w", encoding="utf-8") as file:
        json.dump(comparison, file, indent=4)

    comparison_rows = []

    for name, result in comparison.items():
        comparison_rows.append({
            "model": name,
            "cv_roc_auc_mean": result["cv_roc_auc_mean"],
            "cv_roc_auc_std": result["cv_roc_auc_std"],
            "training_time_seconds": result["training_time_seconds"]
        })

    pd.DataFrame(comparison_rows).to_csv(
        results_dir / "model_comparison.csv",
        index=False
    )

    with open(
        results_dir / "baseline_metrics.json",
        "w",
        encoding="utf-8"
    ) as file:
        json.dump(
            metadata["reference_metrics"],
            file,
            indent=4
        )

    print("\nSaved artifacts:")
    print("artifacts/model.joblib")
    print("artifacts/model_metadata.json")
    print("results/model_comparison.json")
    print("results/model_comparison.csv")
    print("results/baseline_metrics.json")


def main():

    print("=" * 65)
    print("DRIFTGUARD AI - MODEL TRAINING")
    print("=" * 65)

    config = load_config()

    X_train, y_train, X_reference, y_reference = (
        load_datasets(config)
    )

    threshold = config["model"]["prediction_threshold"]

    print("\n1. DATASET INFORMATION")
    print(f"Training features: {X_train.shape}")
    print(f"Reference features: {X_reference.shape}")
    print(f"Training labels: {y_train.shape}")
    print(f"Reference labels: {y_reference.shape}")

    models = build_models(config)

    cv = StratifiedKFold(
        n_splits=5,
        shuffle=True,
        random_state=config["project"]["random_state"]
    )

    comparison = {}

    print("\n2. MODEL CROSS-VALIDATION")

    for name, model in models.items():

        print("\n" + "-" * 65)
        print(f"Evaluating: {name}")
        print("-" * 65)

        start_time = time.perf_counter()

        scores = cross_val_score(
            model,
            X_train,
            y_train,
            cv=cv,
            scoring="roc_auc",
            n_jobs=1,
            error_score="raise"
        )

        elapsed = time.perf_counter() - start_time

        comparison[name] = {
            "cv_roc_auc_scores": scores.tolist(),
            "cv_roc_auc_mean": float(scores.mean()),
            "cv_roc_auc_std": float(scores.std()),
            "training_time_seconds": round(elapsed, 4)
        }

        print(f"Fold scores: {scores.round(4)}")
        print(f"Mean ROC-AUC: {scores.mean():.4f}")
        print(f"Standard deviation: {scores.std():.4f}")
        print(f"Cross-validation time: {elapsed:.2f} seconds")

    best_model_name = max(
        comparison,
        key=lambda name: comparison[name]["cv_roc_auc_mean"]
    )

    best_model = models[best_model_name]

    print("\n3. MODEL SELECTION")
    print(f"Selected model: {best_model_name}")

    print(
        "Selection ROC-AUC: "
        f"{comparison[best_model_name]['cv_roc_auc_mean']:.4f}"
    )

    print("\n4. FINAL MODEL TRAINING")

    start_time = time.perf_counter()

    best_model.fit(X_train, y_train)

    final_training_time = time.perf_counter() - start_time

    print("Final model trained successfully.")
    print(f"Training time: {final_training_time:.2f} seconds")

    print("\n5. REFERENCE DATASET EVALUATION")

    reference_metrics = evaluate_model(
        best_model,
        X_reference,
        y_reference,
        threshold
    )

    print_metrics(reference_metrics)

    metadata = {
        "project": config["project"]["name"],
        "model_name": best_model_name,
        "model_version": "1.0.0",
        "trained_at": datetime.now(timezone.utc).isoformat(),
        "sklearn_version": sklearn.__version__,
        "random_state": config["project"]["random_state"],
        "prediction_threshold": threshold,
        "training_samples": len(X_train),
        "reference_samples": len(X_reference),
        "input_features": X_train.columns.tolist(),
        "numerical_features": config["data"]["numerical_features"],
        "categorical_features": config["data"]["categorical_features"],
        "target": config["data"]["target"],
        "selection_metric": "cross_validated_roc_auc",
        "cross_validation_folds": 5,
        "cross_validation_roc_auc": comparison[
            best_model_name
        ]["cv_roc_auc_mean"],
        "final_training_time_seconds": round(
            final_training_time, 4
        ),
        "reference_metrics": reference_metrics
    }

    print("\n6. SAVING MODEL AND RESULTS")

    save_artifacts(
        best_model,
        metadata,
        comparison,
        config
    )

    print("\n" + "=" * 65)
    print("MODEL TRAINING COMPLETED SUCCESSFULLY")
    print("=" * 65)


if __name__ == "__main__":
    main()
