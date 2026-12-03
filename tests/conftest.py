
import pytest

from ml.preprocessing import (
    load_config,
    load_and_clean_data
)

from simulation.generator import generate_batch


@pytest.fixture(scope="session")
def config():
    return load_config()


@pytest.fixture(scope="session")
def cleaned_data(config):
    return load_and_clean_data(config)


@pytest.fixture(scope="session")
def normal_batch():
    return generate_batch(
        scenario="normal",
        batch_size=500,
        seed=42
    )


@pytest.fixture(scope="session")
def mixed_batch():
    return generate_batch(
        scenario="mixed",
        batch_size=500,
        seed=42
    )

from monitoring.engine import MonitoringEngine
from backend import database


@pytest.fixture(scope="session")
def monitoring_engine():
    return MonitoringEngine()


@pytest.fixture
def isolated_database(tmp_path, monkeypatch):
    database_path = tmp_path / "test_driftguard.db"

    monkeypatch.setattr(
        database,
        "get_database_path",
        lambda: database_path
    )

    database.initialize_database()

    return database_path


@pytest.fixture(scope="session")
def mixed_report(monitoring_engine, mixed_batch):
    return monitoring_engine.run(
        current_df=mixed_batch,
        scenario="mixed",
        persist=False
    )

from fastapi.testclient import TestClient
from backend.main import app


@pytest.fixture
def api_client(isolated_database):
    with TestClient(app) as client:
        yield client


@pytest.fixture
def persisted_api_report(api_client):
    response = api_client.post(
        "/simulate",
        json={
            "scenario": "mixed",
            "batch_size": 500,
            "seed": 42,
            "persist": True
        }
    )

    assert response.status_code == 200

    return response.json()
