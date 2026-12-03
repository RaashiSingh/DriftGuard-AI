
import numpy as np
import pytest

from ml.preprocessing import (
    build_preprocessor,
    split_dataset
)


pytestmark = pytest.mark.unit


def test_dataset_not_empty(cleaned_data):
    assert not cleaned_data.empty


def test_dataset_shape(cleaned_data):
    assert cleaned_data.shape == (7043, 20)


def test_customer_id_removed(cleaned_data):
    assert "customerID" not in cleaned_data.columns


def test_no_missing_values(cleaned_data):
    assert cleaned_data.isna().sum().sum() == 0


def test_target_is_binary(cleaned_data):
    assert set(cleaned_data["Churn"].unique()) == {0, 1}


def test_numerical_features(cleaned_data, config):
    for feature in config["data"]["numerical_features"]:
        assert np.issubdtype(
            cleaned_data[feature].dtype,
            np.number
        )


def test_expected_feature_count(cleaned_data):
    features = cleaned_data.drop(columns=["Churn"])

    assert features.shape[1] == 19


def test_dataset_split_sizes(cleaned_data, config):
    train, reference, production = split_dataset(
        cleaned_data,
        config
    )

    assert len(train) == 4225
    assert len(reference) == 1409
    assert len(production) == 1409

    assert (
        len(train) + len(reference) + len(production)
        == len(cleaned_data)
    )


def test_stratified_split(cleaned_data, config):
    train, reference, production = split_dataset(
        cleaned_data,
        config
    )

    original_rate = cleaned_data["Churn"].mean()

    for subset in [train, reference, production]:
        assert abs(
            subset["Churn"].mean() - original_rate
        ) < 0.01


def test_preprocessor_transformation(cleaned_data, config):
    features = cleaned_data.drop(
        columns=["Churn"]
    ).head(200)

    preprocessor = build_preprocessor(config)

    transformed = preprocessor.fit_transform(features)

    assert transformed.shape[0] == 200
    assert transformed.shape[1] >= 19

    if hasattr(transformed, "toarray"):
        transformed = transformed.toarray()

    assert np.isfinite(transformed).all()
