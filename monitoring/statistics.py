import numpy as np
import pandas as pd

from scipy.stats import ks_2samp, chi2_contingency


def calculate_psi(expected, actual, epsilon=1e-6):
    """Calculate Population Stability Index."""

    expected = np.asarray(expected, dtype=float)
    actual = np.asarray(actual, dtype=float)

    if expected.shape != actual.shape:
        raise ValueError("Distribution shapes must match.")

    if expected.sum() <= 0 or actual.sum() <= 0:
        raise ValueError("Distributions must not be empty.")

    expected = expected / expected.sum()
    actual = actual / actual.sum()

    expected = np.clip(expected, epsilon, None)
    actual = np.clip(actual, epsilon, None)

    expected = expected / expected.sum()
    actual = actual / actual.sum()

    psi = np.sum(
        (actual - expected)
        * np.log(actual / expected)
    )

    return float(psi)


def numerical_values(series):
    """Return valid numerical observations."""

    return (
        pd.to_numeric(series, errors="coerce")
        .replace([np.inf, -np.inf], np.nan)
        .dropna()
        .to_numpy(dtype=float)
    )


def calculate_numerical_psi(current, profile):
    """Calculate numerical PSI using reference bins."""

    values = numerical_values(current)

    if len(values) == 0:
        raise ValueError("No valid numerical observations.")

    edges = np.asarray(
        [float(edge) for edge in profile["bin_edges"]],
        dtype=float
    )

    current_counts, _ = np.histogram(
        values,
        bins=edges
    )

    return calculate_psi(
        profile["bin_proportions"],
        current_counts
    )


def calculate_ks_test(reference, current):
    """Perform the two-sample KS test."""

    reference = numerical_values(reference)
    current = numerical_values(current)

    if len(reference) == 0 or len(current) == 0:
        raise ValueError("KS test requires valid observations.")

    result = ks_2samp(
        reference,
        current,
        alternative="two-sided",
        method="auto"
    )

    return {
        "statistic": float(result.statistic),
        "p_value": float(result.pvalue)
    }


def categorical_counts(series):
    """Return category frequencies."""

    return (
        series.dropna()
        .astype(str)
        .value_counts()
        .to_dict()
    )


def align_categories(reference, current):
    """Align categories across two distributions."""

    reference_counts = categorical_counts(reference)
    current_counts = categorical_counts(current)

    categories = sorted(
        set(reference_counts) | set(current_counts)
    )

    expected = np.array([
        reference_counts.get(category, 0)
        for category in categories
    ])

    actual = np.array([
        current_counts.get(category, 0)
        for category in categories
    ])

    return categories, expected, actual


def calculate_categorical_psi(reference, current):
    """Calculate PSI for categorical features."""

    _, expected, actual = align_categories(
        reference,
        current
    )

    return calculate_psi(expected, actual)


def calculate_chi_square(reference, current):
    """Perform the Chi-square homogeneity test."""

    categories, expected, actual = align_categories(
        reference,
        current
    )

    if expected.sum() == 0 or actual.sum() == 0:
        raise ValueError("Empty categorical distribution.")

    if len(categories) < 2:
        return {
            "statistic": 0.0,
            "p_value": 1.0,
            "degrees_of_freedom": 0,
            "reliable": True
        }

    contingency_table = np.vstack([
        expected,
        actual
    ])

    statistic, p_value, dof, expected_freq = (
        chi2_contingency(
            contingency_table,
            correction=False
        )
    )

    return {
        "statistic": float(statistic),
        "p_value": float(p_value),
        "degrees_of_freedom": int(dof),
        "reliable": bool(
            np.all(expected_freq >= 5)
        )
    }


def benjamini_hochberg(p_values):
    """Adjust p-values for multiple comparisons."""

    p_values = np.asarray(p_values, dtype=float)

    if len(p_values) == 0:
        return []

    n = len(p_values)
    order = np.argsort(p_values)
    ranked = p_values[order]

    adjusted = ranked * n / np.arange(1, n + 1)

    adjusted = np.minimum.accumulate(
        adjusted[::-1]
    )[::-1]

    adjusted = np.clip(adjusted, 0, 1)

    result = np.empty(n)
    result[order] = adjusted

    return result.tolist()


def classify_severity(
    psi,
    warning_threshold=0.10,
    critical_threshold=0.25
):
    """Classify drift severity using PSI."""

    if psi >= critical_threshold:
        return "critical"

    if psi >= warning_threshold:
        return "warning"

    return "stable"
