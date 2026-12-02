import json
import sqlite3

from contextlib import contextmanager

from ml.preprocessing import ROOT_DIR, load_config


def get_database_path():

    config = load_config()

    path = ROOT_DIR / config["storage"]["database_path"]

    path.parent.mkdir(
        parents=True,
        exist_ok=True
    )

    return path


@contextmanager
def get_connection():

    connection = sqlite3.connect(
        get_database_path(),
        timeout=30
    )

    connection.row_factory = sqlite3.Row

    connection.execute(
        "PRAGMA foreign_keys = ON"
    )

    try:

        yield connection

        connection.commit()

    except Exception:

        connection.rollback()

        raise

    finally:

        connection.close()


def initialize_database():

    with get_connection() as connection:

        connection.executescript("""
            CREATE TABLE IF NOT EXISTS monitoring_runs (
                run_id TEXT PRIMARY KEY,
                timestamp TEXT NOT NULL,
                model_name TEXT NOT NULL,
                model_version TEXT NOT NULL,
                scenario TEXT NOT NULL,
                batch_size INTEGER NOT NULL,
                overall_status TEXT NOT NULL,
                processing_status TEXT NOT NULL,
                drifted_features INTEGER NOT NULL,
                prediction_psi REAL,
                performance_status TEXT NOT NULL,
                data_quality_status TEXT NOT NULL,
                total_alerts INTEGER NOT NULL,
                report_json TEXT NOT NULL
            );

            CREATE TABLE IF NOT EXISTS alerts (
                alert_id TEXT PRIMARY KEY,
                run_id TEXT NOT NULL,
                timestamp TEXT NOT NULL,
                alert_type TEXT NOT NULL,
                severity TEXT NOT NULL,
                feature TEXT,
                message TEXT NOT NULL,
                recommendation TEXT NOT NULL,
                FOREIGN KEY (run_id)
                    REFERENCES monitoring_runs(run_id)
                    ON DELETE CASCADE
            );

            CREATE INDEX IF NOT EXISTS idx_runs_timestamp
            ON monitoring_runs(timestamp);

            CREATE INDEX IF NOT EXISTS idx_alerts_run
            ON alerts(run_id);

            CREATE INDEX IF NOT EXISTS idx_alerts_severity
            ON alerts(severity);
        """)


def save_monitoring_run(report):

    initialize_database()

    with get_connection() as connection:

        connection.execute("""
            INSERT INTO monitoring_runs (
                run_id,
                timestamp,
                model_name,
                model_version,
                scenario,
                batch_size,
                overall_status,
                processing_status,
                drifted_features,
                prediction_psi,
                performance_status,
                data_quality_status,
                total_alerts,
                report_json
            )
            VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
        """, (
            report["run_id"],
            report["timestamp"],
            report["model_name"],
            report["model_version"],
            report["scenario"],
            report["batch_size"],
            report["overall_status"],
            report["processing_status"],
            report["data_drift"].get(
                "drifted_feature_count", 0
            ),
            report["prediction_drift"].get("psi"),
            report["performance"]["status"],
            report["data_quality"]["status"],
            report["alert_summary"]["total_alerts"],
            json.dumps(
                report,
                allow_nan=False
            )
        ))

        for alert in report["alerts"]:

            connection.execute("""
                INSERT INTO alerts (
                    alert_id,
                    run_id,
                    timestamp,
                    alert_type,
                    severity,
                    feature,
                    message,
                    recommendation
                )
                VALUES (?, ?, ?, ?, ?, ?, ?, ?)
            """, (
                alert["alert_id"],
                report["run_id"],
                alert["timestamp"],
                alert["alert_type"],
                alert["severity"],
                alert["feature"],
                alert["message"],
                alert["recommendation"]
            ))

    return report["run_id"]


def get_monitoring_history(limit=100):

    initialize_database()

    with get_connection() as connection:

        rows = connection.execute("""
            SELECT
                run_id,
                timestamp,
                model_name,
                model_version,
                scenario,
                batch_size,
                overall_status,
                processing_status,
                drifted_features,
                prediction_psi,
                performance_status,
                data_quality_status,
                total_alerts
            FROM monitoring_runs
            ORDER BY timestamp DESC
            LIMIT ?
        """, (limit,)).fetchall()

        return [dict(row) for row in rows]


def get_monitoring_run(run_id):

    initialize_database()

    with get_connection() as connection:

        row = connection.execute("""
            SELECT report_json
            FROM monitoring_runs
            WHERE run_id = ?
        """, (run_id,)).fetchone()

        if row is None:
            return None

        return json.loads(row["report_json"])


def get_alerts(limit=100, severity=None):

    initialize_database()

    with get_connection() as connection:

        if severity:

            rows = connection.execute("""
                SELECT *
                FROM alerts
                WHERE severity = ?
                ORDER BY timestamp DESC
                LIMIT ?
            """, (severity, limit)).fetchall()

        else:

            rows = connection.execute("""
                SELECT *
                FROM alerts
                ORDER BY timestamp DESC
                LIMIT ?
            """, (limit,)).fetchall()

        return [dict(row) for row in rows]


def get_database_summary():

    initialize_database()

    with get_connection() as connection:

        total_runs = connection.execute("""
            SELECT COUNT(*) FROM monitoring_runs
        """).fetchone()[0]

        total_alerts = connection.execute("""
            SELECT COUNT(*) FROM alerts
        """).fetchone()[0]

        critical_alerts = connection.execute("""
            SELECT COUNT(*) FROM alerts
            WHERE severity = 'critical'
        """).fetchone()[0]

        warning_alerts = connection.execute("""
            SELECT COUNT(*) FROM alerts
            WHERE severity = 'warning'
        """).fetchone()[0]

        status_rows = connection.execute("""
            SELECT overall_status, COUNT(*) AS count
            FROM monitoring_runs
            GROUP BY overall_status
        """).fetchall()

        return {
            "total_runs": total_runs,
            "total_alerts": total_alerts,
            "critical_alerts": critical_alerts,
            "warning_alerts": warning_alerts,
            "status_distribution": {
                row["overall_status"]: row["count"]
                for row in status_rows
            }
        }


if __name__ == "__main__":

    initialize_database()

    print("Database initialized successfully.")

    print(f"Database: {get_database_path()}")

    print(get_database_summary())
