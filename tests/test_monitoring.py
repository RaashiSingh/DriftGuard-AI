
import json
from uuid import UUID

import pytest

from monitoring.run_engine import build_test_batch
from evaluation.metrics import extract_feature_results


pytestmark = pytest.mark.integration


def test_normal_batch_processing(
    monitoring_engine,
    normal_batch
):
    report = monitoring_engine.run(
        normal_batch,
        scenario="normal",
        persist=False
    )

    assert report["processing_status"] == "completed"
    assert report["batch_size"] == 500
    assert report["data_quality"]["status"] == "stable"


def test_mixed_drift_processing(mixed_report):
    assert mixed_report["processing_status"] == "completed"
    assert mixed_report["overall_status"] == "critical"


def test_mixed_feature_detection(mixed_report):
    results = extract_feature_results(
        mixed_report["data_drift"]
    )

    detected = {
        item["feature"]
        for item in results
        if item["drift_detected"]
    }

    assert {
        "MonthlyCharges",
        "tenure",
        "Contract"
    }.issubset(detected)


def test_prediction_drift_detection(mixed_report):
    prediction = mixed_report["prediction_drift"]

    assert prediction["drift_detected"] is True
    assert prediction["severity"] == "critical"


def test_unlabeled_batch_performance(mixed_report):
    assert mixed_report["performance"]["status"] == (
        "unavailable"
    )


def test_performance_degradation(monitoring_engine):
    batch = build_test_batch(
        scenario="performance_degradation",
        batch_size=500,
        seed=42
    )

    report = monitoring_engine.run(
        batch,
        scenario="performance_degradation",
        persist=False
    )

    assert report["processing_status"] == "completed"
    assert report["performance"]["status"] == "critical"


@pytest.mark.parametrize(
    "scenario",
    ["corrupted_data", "missing_column"]
)
def test_invalid_batch_blocked(
    monitoring_engine,
    scenario
):
    batch = build_test_batch(
        scenario=scenario,
        batch_size=500,
        seed=42
    )

    report = monitoring_engine.run(
        batch,
        scenario=scenario,
        persist=False
    )

    assert report["processing_status"] == "blocked"
    assert report["overall_status"] == "critical"
    assert report["processing_reason"] is not None
    assert report["prediction_drift"] == {}
    assert report["data_drift"] == {}


def test_small_batch_blocked(
    monitoring_engine,
    normal_batch
):
    batch = normal_batch.head(10)

    report = monitoring_engine.run(
        batch,
        persist=False
    )

    assert report["processing_status"] == "blocked"
    assert "minimum" in report["processing_reason"]


def test_report_serialization(mixed_report):
    UUID(mixed_report["run_id"])

    serialized = json.dumps(
        mixed_report,
        allow_nan=False
    )

    restored = json.loads(serialized)

    assert restored["run_id"] == mixed_report["run_id"]

    assert restored["alert_summary"]["total_alerts"] == (
        len(restored["alerts"])
    )
