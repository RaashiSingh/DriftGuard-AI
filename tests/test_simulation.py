
import pandas as pd
import pytest

from simulation.generator import generate_batch


pytestmark = pytest.mark.integration


@pytest.mark.parametrize(
    "batch_size",
    [100, 250, 500, 1000]
)
def test_requested_batch_size(batch_size):
    batch = generate_batch(
        scenario="normal",
        batch_size=batch_size,
        seed=42
    )

    assert len(batch) == batch_size


def test_simulation_reproducibility():
    first = generate_batch(
        scenario="normal",
        batch_size=200,
        seed=42
    )

    second = generate_batch(
        scenario="normal",
        batch_size=200,
        seed=42
    )

    pd.testing.assert_frame_equal(first, second)


def test_different_random_seeds():
    first = generate_batch(
        scenario="normal",
        batch_size=200,
        seed=42
    )

    second = generate_batch(
        scenario="normal",
        batch_size=200,
        seed=123
    )

    assert not first.equals(second)


def test_normal_batch_contains_target(normal_batch):
    assert "Churn" in normal_batch.columns


def test_mixed_batch_excludes_original_labels(mixed_batch):
    assert "Churn" not in mixed_batch.columns


@pytest.mark.parametrize(
    "scenario",
    [
        "mild_numerical",
        "severe_numerical",
        "categorical",
        "mixed",
        "unseen_category"
    ]
)
def test_shifted_batch_feature_schema(scenario, config):
    batch = generate_batch(
        scenario=scenario,
        batch_size=200,
        seed=42
    )

    expected_features = set(
        config["data"]["numerical_features"]
        + config["data"]["categorical_features"]
    )

    assert expected_features.issubset(batch.columns)
    assert len(batch) == 200


def test_invalid_scenario():
    with pytest.raises(ValueError):
        generate_batch(
            scenario="invalid_scenario",
            batch_size=200,
            seed=42
        )


def test_mixed_batch_differs_from_normal(
    normal_batch,
    mixed_batch
):
    assert not normal_batch[
        "MonthlyCharges"
    ].equals(
        mixed_batch["MonthlyCharges"]
    )
