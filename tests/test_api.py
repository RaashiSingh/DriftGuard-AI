
import pytest

from evaluation.metrics import EXPECTED_FEATURES


pytestmark = [
    pytest.mark.api,
    pytest.mark.integration
]


def test_root_endpoint(api_client):
    response = api_client.get("/")

    assert response.status_code == 200

    data = response.json()

    assert data["project"] == "DriftGuard AI"
    assert data["status"] == "running"
    assert data["documentation"] == "/docs"


def test_health_endpoint(api_client):
    response = api_client.get("/health")

    assert response.status_code == 200

    data = response.json()

    assert data["status"] == "healthy"
    assert data["database_status"] == "connected"


def test_model_information(api_client):
    response = api_client.get("/model")

    assert response.status_code == 200

    data = response.json()

    assert data["feature_count"] == 19
    assert data["reference_samples"] == 1409

    assert data["model_name"] in {
        "random_forest",
        "logistic_regression"
    }

    assert 0 <= data["reference_metrics"]["roc_auc"] <= 1


def test_available_scenarios(api_client):
    response = api_client.get("/scenarios")

    assert response.status_code == 200

    data = response.json()

    assert data["total_scenarios"] == 9

    names = {
        scenario["name"]
        for scenario in data["scenarios"]
    }

    assert names == set(EXPECTED_FEATURES)


def test_mixed_drift_simulation(api_client):
    response = api_client.post(
        "/simulate",
        json={
            "scenario": "mixed",
            "batch_size": 500,
            "seed": 42,
            "persist": False
        }
    )

    assert response.status_code == 200

    report = response.json()

    assert report["scenario"] == "mixed"
    assert report["batch_size"] == 500
    assert report["overall_status"] == "critical"
    assert report["processing_status"] == "completed"

    summary = api_client.get("/summary").json()

    assert summary["total_runs"] == 0
    assert summary["total_alerts"] == 0


def test_monitoring_history(
    api_client,
    persisted_api_report
):
    response = api_client.get("/history")

    assert response.status_code == 200

    data = response.json()

    assert data["count"] == 1

    assert data["runs"][0]["run_id"] == (
        persisted_api_report["run_id"]
    )


def test_individual_run_retrieval(
    api_client,
    persisted_api_report
):
    run_id = persisted_api_report["run_id"]

    response = api_client.get(
        f"/history/{run_id}"
    )

    assert response.status_code == 200
    assert response.json() == persisted_api_report


def test_critical_alert_filtering(
    api_client,
    persisted_api_report
):
    response = api_client.get(
        "/alerts",
        params={"severity": "critical"}
    )

    assert response.status_code == 200

    data = response.json()

    assert data["count"] > 0

    assert all(
        alert["severity"] == "critical"
        for alert in data["alerts"]
    )


def test_database_summary(
    api_client,
    persisted_api_report
):
    response = api_client.get("/summary")

    assert response.status_code == 200

    data = response.json()

    assert data["total_runs"] == 1

    assert data["total_alerts"] == len(
        persisted_api_report["alerts"]
    )

    assert data["status_distribution"] == {
        "critical": 1
    }


def test_invalid_scenario_validation(api_client):
    response = api_client.post(
        "/simulate",
        json={
            "scenario": "invalid_scenario",
            "batch_size": 500,
            "persist": False
        }
    )

    assert response.status_code == 422


def test_invalid_batch_size_validation(api_client):
    response = api_client.post(
        "/simulate",
        json={
            "scenario": "normal",
            "batch_size": 10,
            "persist": False
        }
    )

    assert response.status_code == 422


def test_missing_run_handling(api_client):
    response = api_client.get(
        "/history/nonexistent-run"
    )

    assert response.status_code == 404

    assert response.json()["detail"] == (
        "Monitoring run not found."
    )


def test_corrupted_data_protection(api_client):
    response = api_client.post(
        "/simulate",
        json={
            "scenario": "corrupted_data",
            "batch_size": 500,
            "seed": 42,
            "persist": False
        }
    )

    assert response.status_code == 200

    report = response.json()

    assert report["processing_status"] == "blocked"
    assert report["overall_status"] == "critical"
    assert report["processing_reason"] is not None


def test_custom_production_monitoring(
    api_client,
    normal_batch
):
    response = api_client.post(
        "/monitor",
        json={
            "records": normal_batch.to_dict(
                orient="records"
            ),
            "persist": False
        }
    )

    assert response.status_code == 200

    report = response.json()

    assert report["scenario"] == "production"
    assert report["processing_status"] == "completed"
    assert report["batch_size"] == len(normal_batch)


def test_missing_feature_protection(api_client):
    response = api_client.post(
        "/monitor",
        json={
            "records": [
                {"tenure": 12}
                for _ in range(100)
            ],
            "persist": False
        }
    )

    assert response.status_code == 200

    report = response.json()

    assert report["processing_status"] == "blocked"
    assert report["overall_status"] == "critical"
    assert report["data_drift"] == {}
    assert report["prediction_drift"] == {}
