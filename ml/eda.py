from pathlib import Path

import pandas as pd


# Project paths
ROOT_DIR = Path(__file__).resolve().parents[1]
DATA_PATH = ROOT_DIR / "data" / "raw" / "telco_churn.csv"


def run_eda():

    # Load the dataset
    df = pd.read_csv(DATA_PATH)

    print("=" * 65)
    print("DRIFTGUARD AI - EXPLORATORY DATA ANALYSIS")
    print("=" * 65)

    # 1. Dataset dimensions
    print("\n1. DATASET DIMENSIONS")
    print(f"Number of rows: {df.shape[0]}")
    print(f"Number of columns: {df.shape[1]}")

    # 2. Column names
    print("\n2. COLUMN NAMES")
    print(df.columns.tolist())

    # 3. First five records
    print("\n3. FIRST FIVE RECORDS")
    print(df.head())

    # 4. Dataset information
    print("\n4. DATASET INFORMATION")
    df.info()

    # 5. Missing values
    print("\n5. MISSING VALUES")
    print(df.isna().sum())

    # 6. Duplicate records
    print("\n6. DUPLICATE RECORDS")
    print(f"Duplicate rows: {df.duplicated().sum()}")
    print(
        f"Duplicate customer IDs: "
        f"{df['customerID'].duplicated().sum()}"
    )

    # 7. Check invalid TotalCharges values
    print("\n7. TOTAL CHARGES DATA QUALITY")

    converted_charges = pd.to_numeric(
        df["TotalCharges"],
        errors="coerce"
    )

    invalid_mask = (
        converted_charges.isna()
        & df["TotalCharges"].notna()
    )

    print(f"Original data type: {df['TotalCharges'].dtype}")
    print(f"Invalid numeric values: {invalid_mask.sum()}")
    print(
        f"Missing after conversion: "
        f"{converted_charges.isna().sum()}"
    )

    print("\nAffected records:")
    print(
        df.loc[
            converted_charges.isna(),
            ["customerID", "tenure", "MonthlyCharges", "TotalCharges"]
        ]
    )

    # 8. Numerical feature statistics
    print("\n8. NUMERICAL FEATURE STATISTICS")

    numerical_data = df[["tenure", "MonthlyCharges"]].copy()
    numerical_data["TotalCharges"] = converted_charges

    print(numerical_data.describe().round(2))

    # 9. Categorical feature distributions
    print("\n9. CATEGORICAL FEATURE DISTRIBUTIONS")

    categorical_columns = [
        column for column in df.columns
        if column not in [
            "customerID",
            "Churn",
            "tenure",
            "MonthlyCharges",
            "TotalCharges"
        ]
    ]

    for column in categorical_columns:
        print(f"\nFeature: {column}")
        print(df[column].value_counts(dropna=False))

    # 10. Target distribution
    print("\n10. TARGET VARIABLE DISTRIBUTION")

    target_counts = df["Churn"].value_counts()
    target_percentages = (
        df["Churn"].value_counts(normalize=True) * 100
    )

    target_summary = pd.DataFrame({
        "Count": target_counts,
        "Percentage": target_percentages.round(2)
    })

    print(target_summary)

    print("\n" + "=" * 65)
    print("EDA COMPLETED SUCCESSFULLY")
    print("=" * 65)


if __name__ == "__main__":
    run_eda()
