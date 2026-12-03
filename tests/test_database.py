
import pytest

from backend import database


pytestmark = pytest.mark.integration


def test_database_initialization(isolated_database):
    assert isolated_database.exists()

    summary = database.get_database_summary()

    assert summary["total_runs"] == 0
    assert summary["total_alerts"] == 0


def test_save_monitoring_run(
    isolated_database,
    mixed_report
):
    run_id = database.save_monitoring_run(
        mixed_report
    )

    assert run_id == mixed_report["run_id"]

    summary = database.get_database_summary()

    assert summary["total_runs"] == 1
    assert summary["total_alerts"] == len(
        mixed_report["alerts"]
    )


def test_retrieve_monitoring_run(
    isolated_database,
    mixed_report
):
    database.save_monitoring_run(mixed_report)

    restored = database.get_monitoring_run(
        mixed_report["run_id"]
    )

    assert restored == mixed_report


def test_monitoring_history(
    isolated_database,
    mixed_report
):
    database.save_monitoring_run(mixed_report)

    history = database.get_monitoring_history(
        limit=10
    )

    assert len(history) == 1

    assert history[0]["run_id"] == (
        mixed_report["run_id"]
    )

    assert history[0]["scenario"] == "mixed"


def test_critical_alert_filter(
    isolated_database,
    mixed_report
):
    database.save_monitoring_run(mixed_report)

    alerts = database.get_alerts(
        severity="critical"
    )

    assert len(alerts) > 0

    assert all(
        alert["severity"] == "critical"
        for alert in alerts
    )
