from pathlib import Path

import numpy as np
import pandas as pd
import yaml

from sklearn.compose import ColumnTransformer
from sklearn.impute import SimpleImputer
from sklearn.model_selection import train_test_split
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler


ROOT_DIR = Path(__file__).resolve().parents[1]


def load_config():
    """Load project configuration."""

    config_path = ROOT_DIR / "config.yaml"

    with open(config_path, "r", encoding="utf-8") as file:
        return yaml.safe_load(file)


def clean_data(df):
    """Apply deterministic data cleaning rules."""

    df = df.copy()

    numerical_features = [
        "tenure",
        "MonthlyCharges",
        "TotalCharges"
    ]

    # Convert numerical columns to numeric values
    for column in numerical_features:
        df[column] = pd.to_numeric(
            df[column],
            errors="coerce"
        )

    # Domain-aware handling of new customers
    zero_tenure_mask = (
        df["TotalCharges"].isna()
        & df["tenure"].eq(0)
    )

    df.loc[zero_tenure_mask, "TotalCharges"] = 0.0

    # Treat SeniorCitizen as a categorical feature
    df["SeniorCitizen"] = (
        df["SeniorCitizen"]
        .astype(object)
        .map(
            lambda value: str(value)
            if pd.notna(value)
            else np.nan
        )
    )

    return df


def load_and_clean_data(config):
    """Load raw data and prepare features and target."""

    data_path = ROOT_DIR / config["data"]["raw_path"]

    df = pd.read_csv(data_path)

    target_column = config["data"]["target"]
    id_column = config["data"]["id_column"]

    feature_columns = (
        config["data"]["numerical_features"]
        + config["data"]["categorical_features"]
    )

    required_columns = (
        feature_columns
        + [target_column, id_column]
    )

    missing_columns = [
        column for column in required_columns
        if column not in df.columns
    ]

    if missing_columns:
        raise ValueError(
            f"Missing required columns: {missing_columns}"
        )

    if df[id_column].isna().any():
        raise ValueError("Missing customer IDs detected.")

    if df[id_column].duplicated().any():
        raise ValueError("Duplicate customer IDs detected.")

    df = clean_data(df)

    # Convert target labels into binary values
    df[target_column] = (
        df[target_column]
        .astype("string")
        .str.strip()
        .map({"No": 0, "Yes": 1})
    )

    if df[target_column].isna().any():
        raise ValueError("Invalid target labels detected.")

    df[target_column] = df[target_column].astype(int)

    # Remove customerID and retain required features
    df = df[feature_columns + [target_column]]

    return df


def build_preprocessor(config):
    """Build reusable sklearn preprocessing pipeline."""

    numerical_features = (
        config["data"]["numerical_features"]
    )

    categorical_features = (
        config["data"]["categorical_features"]
    )

    numerical_pipeline = Pipeline(
        steps=[
            (
                "imputer",
                SimpleImputer(strategy="median")
            ),
            (
                "scaler",
                StandardScaler()
            )
        ]
    )

    categorical_pipeline = Pipeline(
        steps=[
            (
                "imputer",
                SimpleImputer(strategy="most_frequent")
            ),
            (
                "encoder",
                OneHotEncoder(handle_unknown="ignore")
            )
        ]
    )

    preprocessor = ColumnTransformer(
        transformers=[
            (
                "numerical",
                numerical_pipeline,
                numerical_features
            ),
            (
                "categorical",
                categorical_pipeline,
                categorical_features
            )
        ],
        remainder="drop"
    )

    return preprocessor


def split_dataset(df, config):
    """Create independent train, reference and production sets."""

    target_column = config["data"]["target"]
    random_state = config["project"]["random_state"]

    train_size = config["split"]["train_size"]
    reference_size = config["split"]["reference_size"]
    production_size = config["split"]["production_size"]

    if not np.isclose(
        train_size + reference_size + production_size,
        1.0
    ):
        raise ValueError("Split proportions must sum to 1.")

    if min(train_size, reference_size, production_size) <= 0:
        raise ValueError("Split proportions must be positive.")

    train_df, remaining_df = train_test_split(
        df,
        train_size=train_size,
        random_state=random_state,
        stratify=df[target_column]
    )

    relative_reference_size = (
        reference_size / (reference_size + production_size)
    )

    reference_df, production_df = train_test_split(
        remaining_df,
        train_size=relative_reference_size,
        random_state=random_state,
        stratify=remaining_df[target_column]
    )

    # Verify that the splits do not overlap
    assert set(train_df.index).isdisjoint(reference_df.index)
    assert set(train_df.index).isdisjoint(production_df.index)
    assert set(reference_df.index).isdisjoint(production_df.index)

    assert (
        len(train_df)
        + len(reference_df)
        + len(production_df)
        == len(df)
    )

    return train_df, reference_df, production_df


def save_datasets(train_df, reference_df, production_df, config):
    """Save prepared datasets."""

    processed_dir = (
        ROOT_DIR / config["data"]["processed_dir"]
    )

    reference_dir = (
        ROOT_DIR / config["data"]["reference_dir"]
    )

    processed_dir.mkdir(parents=True, exist_ok=True)
    reference_dir.mkdir(parents=True, exist_ok=True)

    train_df.to_csv(
        processed_dir / "train.csv",
        index=False
    )

    reference_df.to_csv(
        reference_dir / "reference.csv",
        index=False
    )

    production_df.to_csv(
        processed_dir / "production.csv",
        index=False
    )


def print_split_summary(name, df, target_column):
    """Display dataset dimensions and target distribution."""

    print(f"\n{name}")
    print(f"Shape: {df.shape}")
    print(f"Missing values: {df.isna().sum().sum()}")

    print("Target distribution:")

    distribution = pd.DataFrame({
        "Count": df[target_column].value_counts(),
        "Percentage": (
            df[target_column]
            .value_counts(normalize=True)
            .mul(100)
            .round(2)
        )
    })

    print(distribution)


def main():

    print("=" * 65)
    print("DRIFTGUARD AI - DATA PREPROCESSING")
    print("=" * 65)

    config = load_config()

    df = load_and_clean_data(config)

    target_column = config["data"]["target"]

    print("\n1. CLEANED DATASET")
    print(f"Shape: {df.shape}")
    print(f"Input features: {df.shape[1] - 1}")
    print(f"Target column: {target_column}")
    print(f"Remaining missing values: {df.isna().sum().sum()}")

    print("\n2. FEATURE TYPES")
    print(df.dtypes)

    train_df, reference_df, production_df = split_dataset(
        df,
        config
    )

    print("\n3. DATASET SPLIT SUMMARY")

    print_split_summary(
        "TRAINING DATASET",
        train_df,
        target_column
    )

    print_split_summary(
        "REFERENCE DATASET",
        reference_df,
        target_column
    )

    print_split_summary(
        "PRODUCTION SIMULATION DATASET",
        production_df,
        target_column
    )

    save_datasets(
        train_df,
        reference_df,
        production_df,
        config
    )

    print("\n4. SAVED DATASETS")
    print("data/processed/train.csv")
    print("data/reference/reference.csv")
    print("data/processed/production.csv")

    print("\n5. VALIDATION")
    print("Dataset overlap: None")
    print("All customer records preserved.")
    print("Preprocessing pipeline defined.")
    print("Pipeline fitting deferred to model training.")

    print("\n" + "=" * 65)
    print("PREPROCESSING COMPLETED SUCCESSFULLY")
    print("=" * 65)


if __name__ == "__main__":
    main()
