import numpy as np
import pandas as pd


def check_data_quality(
    current_df,
    baseline,
    missing_warning=0.01,
    missing_critical=0.05
):
    """Check production batch data quality."""

    numerical_features = baseline[
        "numerical_features"
    ]

    categorical_features = baseline[
        "categorical_features"
    ]

    expected_features = (
        numerical_features + categorical_features
    )

    issues = []

    feature_quality = {}

    def add_issue(
        feature,
        issue_type,
        severity,
        count,
        rate,
        details=None
    ):

        issues.append({
            "feature": feature,
            "issue_type": issue_type,
            "severity": severity,
            "count": int(count),
            "rate": float(rate),
            "details": details
        })

    def rate_severity(rate):

        if rate >= missing_critical:
            return "critical"

        if rate >= missing_warning:
            return "warning"

        return "stable"

    total_rows = len(current_df)

    if total_rows == 0:

        add_issue(
            "dataset",
            "empty_batch",
            "critical",
            0,
            0.0
        )

    missing_columns = [
        feature
        for feature in expected_features
        if feature not in current_df.columns
    ]

    extra_columns = [
        column
        for column in current_df.columns
        if column not in expected_features
        and column != "Churn"
    ]

    for feature in missing_columns:

        add_issue(
            feature,
            "missing_column",
            "critical",
            total_rows,
            1.0
        )

    if current_df.columns.duplicated().any():

        add_issue(
            "dataset",
            "duplicate_columns",
            "critical",
            int(current_df.columns.duplicated().sum()),
            0.0
        )

        return {
            "status": "critical",
            "total_rows": total_rows,
            "missing_columns": missing_columns,
            "extra_columns": extra_columns,
            "issues": issues,
            "feature_quality": {}
        }

    for feature in expected_features:

        if feature not in current_df.columns:
            continue

        series = current_df[feature]

        blank_mask = (
            series.astype("string")
            .str.strip()
            .eq("")
            .fillna(False)
        )

        missing_mask = (
            series.isna() | blank_mask
        )

        missing_count = int(
            missing_mask.sum()
        )

        missing_rate = (
            missing_count / total_rows
            if total_rows else 0.0
        )

        severity = rate_severity(
            missing_rate
        )

        if missing_count > 0:

            add_issue(
                feature,
                "missing_values",
                severity,
                missing_count,
                missing_rate
            )

        profile = {
            "missing_count": missing_count,
            "missing_rate": missing_rate,
            "invalid_count": 0,
            "unseen_categories": []
        }

        if feature in numerical_features:

            numeric = pd.to_numeric(
                series,
                errors="coerce"
            )

            numeric = numeric.replace(
                [np.inf, -np.inf],
                np.nan
            )

            invalid_mask = (
                numeric.isna() & ~missing_mask
            )

            invalid_count = int(
                invalid_mask.sum()
            )

            profile["invalid_count"] = (
                invalid_count
            )

            if invalid_count > 0:

                add_issue(
                    feature,
                    "invalid_numeric_values",
                    "critical",
                    invalid_count,
                    invalid_count / total_rows
                )

            if feature == "tenure":

                invalid_range = (
                    (numeric < 0)
                    | ((numeric % 1) != 0)
                ) & numeric.notna()

            else:

                invalid_range = (
                    numeric < 0
                )

            range_count = int(
                invalid_range.sum()
            )

            profile["invalid_range_count"] = (
                range_count
            )

            if range_count > 0:

                add_issue(
                    feature,
                    "invalid_range",
                    "critical",
                    range_count,
                    range_count / total_rows
                )

            reference_profile = baseline[
                "feature_profiles"
            ][feature]

            outside_reference = (
                (numeric < reference_profile["min"])
                | (numeric > reference_profile["max"])
            )

            profile["outside_reference_count"] = int(
                outside_reference.sum()
            )

        else:

            valid = series.loc[
                ~missing_mask
            ].astype(str)

            reference_categories = set(
                baseline["feature_profiles"][
                    feature
                ]["categories"]
            )

            unseen = sorted(
                set(valid) - reference_categories
            )

            unseen_count = int(
                valid.isin(unseen).sum()
            )

            profile["unseen_categories"] = unseen

            profile["unseen_count"] = unseen_count

            if unseen_count > 0:

                unseen_rate = (
                    unseen_count / total_rows
                )

                add_issue(
                    feature,
                    "unseen_categories",
                    (
                        "critical"
                        if unseen_rate >= 0.05
                        else "warning"
                    ),
                    unseen_count,
                    unseen_rate,
                    unseen
                )

        feature_quality[feature] = profile

    duplicate_rows = int(
        current_df.duplicated().sum()
    )

    duplicate_rate = (
        duplicate_rows / total_rows
        if total_rows else 0.0
    )

    severities = [
        issue["severity"]
        for issue in issues
    ]

    if "critical" in severities:

        status = "critical"

    elif "warning" in severities:

        status = "warning"

    else:

        status = "stable"

    return {
        "status": status,
        "total_rows": total_rows,
        "expected_feature_count": len(
            expected_features
        ),
        "missing_columns": missing_columns,
        "extra_columns": extra_columns,
        "duplicate_rows": duplicate_rows,
        "duplicate_rate": duplicate_rate,
        "total_issues": len(issues),
        "critical_issues": sum(
            issue["severity"] == "critical"
            for issue in issues
        ),
        "warning_issues": sum(
            issue["severity"] == "warning"
            for issue in issues
        ),
        "issues": issues,
        "feature_quality": feature_quality
    }
