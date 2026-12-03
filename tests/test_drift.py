
import numpy as np
import pytest

from monitoring.statistics import calculate_psi


pytestmark = pytest.mark.unit


def test_identical_distribution_psi():
    expected = np.array([0.2, 0.3, 0.5])
    actual = np.array([0.2, 0.3, 0.5])

    result = calculate_psi(expected, actual)

    assert result == pytest.approx(0.0)


def test_shifted_distribution_psi():
    expected = np.array([0.2, 0.3, 0.5])
    actual = np.array([0.7, 0.2, 0.1])

    result = calculate_psi(expected, actual)

    assert result > 0.25


def test_psi_is_nonnegative():
    expected = np.array([0.4, 0.3, 0.3])
    actual = np.array([0.3, 0.4, 0.3])

    assert calculate_psi(expected, actual) >= 0


def test_psi_with_zero_values():
    expected = np.array([0.5, 0.5, 0.0])
    actual = np.array([0.4, 0.4, 0.2])

    result = calculate_psi(expected, actual)

    assert np.isfinite(result)
    assert result > 0


def test_psi_increases_with_shift():
    expected = np.array([0.3, 0.3, 0.4])

    mild = np.array([0.35, 0.30, 0.35])
    severe = np.array([0.80, 0.10, 0.10])

    mild_psi = calculate_psi(expected, mild)
    severe_psi = calculate_psi(expected, severe)

    assert severe_psi > mild_psi


def test_psi_symmetry():
    expected = np.array([0.2, 0.3, 0.5])
    actual = np.array([0.4, 0.4, 0.2])

    forward = calculate_psi(expected, actual)
    reverse = calculate_psi(actual, expected)

    assert forward == pytest.approx(reverse)


def test_psi_against_manual_calculation():
    expected = np.array([0.4, 0.6])
    actual = np.array([0.6, 0.4])

    manual = np.sum(
        (actual - expected)
        * np.log(actual / expected)
    )

    result = calculate_psi(expected, actual)

    assert result == pytest.approx(
        manual,
        abs=1e-5
    )

from monitoring.statistics import (
    benjamini_hochberg,
    classify_severity
)


def test_psi_mismatched_shapes():
    with pytest.raises(ValueError):
        calculate_psi(
            [0.5, 0.5],
            [0.2, 0.3, 0.5]
        )


def test_psi_empty_distribution():
    with pytest.raises(ValueError):
        calculate_psi(
            [0, 0],
            [0.5, 0.5]
        )


def test_benjamini_hochberg_correction():
    p_values = [0.01, 0.04, 0.03, 0.002]

    adjusted = benjamini_hochberg(p_values)

    assert adjusted == pytest.approx([
        0.02, 0.04, 0.04, 0.008
    ])


def test_benjamini_hochberg_empty_input():
    assert benjamini_hochberg([]) == []


def test_drift_severity_boundaries():
    assert classify_severity(0.0) == "stable"
    assert classify_severity(0.099) == "stable"
    assert classify_severity(0.10) == "warning"
    assert classify_severity(0.249) == "warning"
    assert classify_severity(0.25) == "critical"
    assert classify_severity(0.80) == "critical"
