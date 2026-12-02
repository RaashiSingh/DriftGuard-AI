import argparse
import json

import pandas as pd

from ml.preprocessing import ROOT_DIR, load_config

from monitoring.engine import MonitoringEngine

from monitoring.run_health_check import (
    create_corrupted_batch
)

from simulation.generator import (
    SCENARIOS,
    generate_batch
)

from backend.database import (
    get_database_summary,
    get_monitoring_history,
    get_monitoring_run
)


def build_test_batch(scenario, batch_size, seed):

    if scenario in SCENARIOS:

        return generate_batch(
            scenario=scenario,
            batch_size=batch_size,
            seed=seed
        )

    batch = generate_batch(
        scenario="normal",
        batch_size=batch_size,
        seed=seed
    )

    if scenario == "performance_degradation":

        target = load_config()["data"]["target"]

        batch[target] = 1 - batch[target]

    elif scenario == "corrupted_data":

        batch = create_corrupted_batch(batch)

    elif scenario == "missing_column":

        batch = batch.drop(columns=["Contract"])

    return batch


def print_summary(report):

    print("\n" + "-" * 65)

    print(
        f"SCENARIO: {report['scenario'].upper()}"
    )

    print("-" * 65)

    print(f"Run ID: {report['run_id']}")

    print(f"Batch size: {report['batch_size']}")

    print(
        f"Processing: "
        f"{report['processing_status'].upper()}"
    )

    print(
        f"Overall status: "
        f"{report['overall_status'].upper()}"
    )

    print(
        f"Data drift: "
        f"{report['data_drift'].get('overall_status', 'unavailable').upper()}"
    )

    print(
        f"Prediction drift: "
        f"{report['prediction_drift'].get('severity', 'unavailable').upper()}"
    )

    print(
        f"Performance: "
        f"{report['performance']['status'].upper()}"
    )

    print(
        f"Data quality: "
        f"{report['data_quality']['status'].upper()}"
    )

    print(
        f"Total alerts: "
        f"{report['alert_summary']['total_alerts']}"
    )

    if report["processing_reason"]:

        print(
            f"Reason: {report['processing_reason']}"
        )

    for alert in report["alerts"]:

        print(
            f"[{alert['severity'].upper()}] "
            f"{alert['message']}"
        )

    print(
        f"Recommendation: "
        f"{report['recommendation']}"
    )


def main():

    config = load_config()

    scenarios = list(SCENARIOS) + [
        "performance_degradation",
        "corrupted_data",
        "missing_column"
    ]

    parser = argparse.ArgumentParser(
        description="DriftGuard AI unified monitoring engine"
    )

    parser.add_argument(
        "--scenario",
        choices=["all"] + scenarios,
        default="all"
    )

    parser.add_argument(
        "--batch-size",
        type=int,
        default=500
    )

    parser.add_argument(
        "--seed",
        type=int,
        default=config["project"]["random_state"]
    )

    args = parser.parse_args()

    engine = MonitoringEngine()

    selected = (
        scenarios
        if args.scenario == "all"
        else [args.scenario]
    )

    reports = []

    print("=" * 65)

    print("DRIFTGUARD AI - UNIFIED MONITORING ENGINE")

    print("=" * 65)

    for scenario in selected:

        batch = build_test_batch(
            scenario,
            args.batch_size,
            args.seed
        )

        report = engine.run(
            current_df=batch,
            scenario=scenario,
            persist=True
        )

        print_summary(report)

        saved = get_monitoring_run(
            report["run_id"]
        )

        assert saved is not None

        assert saved["run_id"] == report["run_id"]

        reports.append(report)

    print("\n" + "=" * 65)

    print("MONITORING RUN SUMMARY")

    print("=" * 65)

    rows = []

    for report in reports:

        rows.append({
            "Scenario": report["scenario"],
            "Status": report["overall_status"],
            "Processing": report["processing_status"],
            "Alerts": report["alert_summary"]["total_alerts"]
        })

    print(
        pd.DataFrame(rows).to_string(index=False)
    )

    print("\nDATABASE SUMMARY")

    summary = get_database_summary()

    print(json.dumps(summary, indent=4))

    history = get_monitoring_history(limit=10)

    print(f"\nHistory records retrieved: {len(history)}")

    results_dir = ROOT_DIR / "results"

    results_dir.mkdir(
        parents=True,
        exist_ok=True
    )

    output_path = (
        results_dir / "unified_monitoring_report.json"
    )

    with open(
        output_path,
        "w",
        encoding="utf-8"
    ) as file:

        json.dump(
            reports,
            file,
            indent=4,
            allow_nan=False
        )

    print("\nSaved report:")

    print(output_path.relative_to(ROOT_DIR))

    print("\n" + "=" * 65)

    print("UNIFIED MONITORING COMPLETED SUCCESSFULLY")

    print("=" * 65)


if __name__ == "__main__":

    main()
