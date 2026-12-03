
import pytest

from evaluation.metrics import (
    safe_divide,
    calculate_feature_metrics,
    EXPECTED_FEATURES
)


pytestmark = pytest.mark.unit


def test_safe_division():
    assert safe_divide(5, 10) == 0.5


def test_zero_denominator():
    assert safe_divide(5, 0) is None


def test_scenario_count():
    assert len(EXPECTED_FEATURES) == 9


def test_normal_expected_features():
    assert EXPECTED_FEATURES["normal"] == set()


def test_mixed_expected_features():
    assert EXPECTED_FEATURES["mixed"] == {
        "MonthlyCharges",
        "tenure",
        "Contract"
    }


def test_perfect_feature_detection():
    rows = [
        {
            "feature_evaluation": True,
            "true_positives": 10,
            "false_positives": 0,
            "false_negatives": 0,
            "true_negatives": 90,
            "error": None
        }
    ]

    result = calculate_feature_metrics(rows)

    assert result["precision"] == 1.0
    assert result["recall"] == 1.0
    assert result["f1_score"] == 1.0
    assert result["accuracy"] == 1.0
    assert result["false_positive_rate"] == 0.0


def test_imperfect_feature_detection():
    rows = [
        {
            "feature_evaluation": True,
            "true_positives": 8,
            "false_positives": 2,
            "false_negatives": 2,
            "true_negatives": 88,
            "error": None
        }
    ]

    result = calculate_feature_metrics(rows)

    assert result["precision"] == pytest.approx(0.8)
    assert result["recall"] == pytest.approx(0.8)
    assert result["f1_score"] == pytest.approx(0.8)
    assert result["accuracy"] == pytest.approx(0.96)

    assert result["false_positive_rate"] == pytest.approx(
        2 / 90
    )


def test_execution_errors_excluded():
    rows = [
        {
            "feature_evaluation": True,
            "error": "Simulated execution error"
        }
    ]

    result = calculate_feature_metrics(rows)

    assert result["evaluated_runs"] == 0
    assert result["precision"] is None
    assert result["recall"] is None


def test_ineligible_runs_excluded():
    rows = [
        {
            "feature_evaluation": False,
            "error": None
        }
    ]

    result = calculate_feature_metrics(rows)

    assert result["evaluated_runs"] == 0


def test_empty_evaluation():
    result = calculate_feature_metrics([])

    assert result["evaluated_runs"] == 0
    assert result["accuracy"] is None
    assert result["f1_score"] is None


def test_feature_metric_aggregation():
    rows = [
        {
            "feature_evaluation": True,
            "true_positives": 5,
            "false_positives": 1,
            "false_negatives": 0,
            "true_negatives": 14,
            "error": None
        },
        {
            "feature_evaluation": True,
            "true_positives": 3,
            "false_positives": 1,
            "false_negatives": 2,
            "true_negatives": 14,
            "error": None
        }
    ]

    result = calculate_feature_metrics(rows)

    assert result["evaluated_runs"] == 2
    assert result["true_positives"] == 8
    assert result["false_positives"] == 2
    assert result["false_negatives"] == 2
    assert result["true_negatives"] == 28
    assert result["precision"] == pytest.approx(0.8)
    assert result["recall"] == pytest.approx(0.8)
