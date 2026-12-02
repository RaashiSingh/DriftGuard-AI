import argparse
import json
from datetime import datetime, timezone

import pandas as pd

from ml.preprocessing import (
    ROOT_DIR,
    load_config
)

from simulation.generator import (
    SCENARIOS,
    generate_batch,
    get_scenario_information
)

from monitoring.run_monitoring import monitor_batch


def run_scenario(
    scenario,
    batch_size=None,
    seed=None
):

    config = load_config()

    if batch_size is None:
        batch_size = config["simulation"]["batch_size"]

    if seed is None:
        seed = config["project"]["random_state"]

    scenario_info = get_scenario_information(scenario)

    batch = generate_batch(
        scenario=scenario,
        batch_size=batch_size,
        seed=seed,
        config=config
    )

    report = monitor_batch(batch)

    report["simulation"] = {
        **scenario_info,
        "batch_size": len(batch),
        "seed": seed,
        "generated_at": datetime.now(
            timezone.utc
        ).isoformat(),
        "synthetic": True,
        "labels_available": (
            config["data"]["target"] in batch.columns
        )
    }

    affected_features = set(
        scenario_info["affected_features"]
    )

    detected_features = set(
        report["data_drift"]["drifted_features"]
    )

    detected_expected = (
        affected_features & detected_features
    )

    missed_features = (
        affected_features - detected_features
    )

    additional_alerts = (
        detected_features - affected_features
    )

    report["simulation_evaluation"] = {
        "expected_affected_features": sorted(
            affected_features
        ),
        "detected_expected_features": sorted(
            detected_expected
        ),
        "missed_expected_features": sorted(
            missed_features
        ),
        "additional_alerted_features": sorted(
            additional_alerts
        ),
        "detection_rate": (
            len(detected_expected) / len(affected_features)
            if affected_features else None
        )
    }

    return batch, report


def save_scenario_results(batch, report):

    scenario = report["simulation"]["scenario"]

    batch_dir = ROOT_DIR / "data" / "simulated"

    results_dir = ROOT_DIR / "results" / "simulations"

    batch_dir.mkdir(
        parents=True,
        exist_ok=True
    )

    results_dir.mkdir(
        parents=True,
        exist_ok=True
    )

    batch_path = batch_dir / f"{scenario}.csv"

    report_path = results_dir / f"{scenario}.json"

    batch.to_csv(
        batch_path,
        index=False
    )

    with open(
        report_path,
        "w",
        encoding="utf-8"
    ) as file:

        json.dump(
            report,
            file,
            indent=4,
            allow_nan=False
        )

    return batch_path, report_path


def print_scenario_summary(report):

    simulation = report["simulation"]

    data_drift = report["data_drift"]

    prediction_drift = report["prediction_drift"]

    evaluation = report["simulation_evaluation"]

    print("\n" + "-" * 65)

    print(
        f"SCENARIO: {simulation['scenario'].upper()}"
    )

    print("-" * 65)

    print(
        f"Description: {simulation['description']}"
    )

    print(f"Batch size: {simulation['batch_size']}")

    print(
        f"Overall status: "
        f"{report['overall_status'].upper()}"
    )

    print(
        f"Drifted features: "
        f"{data_drift['drifted_feature_count']}"
        f"/{data_drift['total_features']}"
    )

    print(
        f"Prediction PSI: "
        f"{prediction_drift['psi']:.4f}"
    )

    print(
        f"Prediction severity: "
        f"{prediction_drift['severity'].upper()}"
    )

    print(
        f"Expected affected features: "
        f"{evaluation['expected_affected_features']}"
    )

    print(
        f"Detected expected features: "
        f"{evaluation['detected_expected_features']}"
    )

    print(
        f"Missed expected features: "
        f"{evaluation['missed_expected_features']}"
    )

    print(
        f"Additional alerted features: "
        f"{evaluation['additional_alerted_features']}"
    )

    if evaluation["detection_rate"] is not None:

        print(
            f"Detection rate: "
            f"{evaluation['detection_rate']:.2%}"
        )

    print("\nTop 5 feature drift scores:")

    rows = []

    for result in data_drift["feature_results"][:5]:

        rows.append({
            "Feature": result["feature"],
            "PSI": round(result["psi"], 4),
            "Severity": result["severity"].upper()
        })

    print(
        pd.DataFrame(rows).to_string(index=False)
    )

    print(
        f"\nRecommendation: "
        f"{report['recommendation']}"
    )


def run_all_scenarios(batch_size, seed):

    summary_rows = []

    for scenario in SCENARIOS:

        batch, report = run_scenario(
            scenario=scenario,
            batch_size=batch_size,
            seed=seed
        )

        print_scenario_summary(report)

        save_scenario_results(batch, report)

        evaluation = report["simulation_evaluation"]

        summary_rows.append({
            "scenario": scenario,
            "batch_size": len(batch),
            "overall_status": report["overall_status"],
            "drifted_features": report[
                "data_drift"
            ]["drifted_feature_count"],
            "critical_features": report[
                "data_drift"
            ]["critical_count"],
            "warning_features": report[
                "data_drift"
            ]["warning_count"],
            "prediction_psi": round(
                report["prediction_drift"]["psi"],
                6
            ),
            "prediction_severity": report[
                "prediction_drift"
            ]["severity"],
            "expected_features": len(
                evaluation["expected_affected_features"]
            ),
            "detected_expected_features": len(
                evaluation["detected_expected_features"]
            ),
            "detection_rate": evaluation[
                "detection_rate"
            ]
        })

    summary_df = pd.DataFrame(summary_rows)

    results_dir = ROOT_DIR / "results"

    results_dir.mkdir(
        parents=True,
        exist_ok=True
    )

    summary_df.to_csv(
        results_dir / "simulation_summary.csv",
        index=False
    )

    with open(
        results_dir / "simulation_summary.json",
        "w",
        encoding="utf-8"
    ) as file:

        json.dump(
            summary_rows,
            file,
            indent=4,
            allow_nan=False
        )

    print("\n" + "=" * 65)

    print("SIMULATION SUMMARY")

    print("=" * 65)

    print(
        summary_df[
            [
                "scenario",
                "overall_status",
                "drifted_features",
                "prediction_psi",
                "prediction_severity"
            ]
        ].to_string(index=False)
    )

    print("\nSaved summary files:")

    print("results/simulation_summary.csv")

    print("results/simulation_summary.json")


def main():

    config = load_config()

    parser = argparse.ArgumentParser(
        description="DriftGuard AI production simulator"
    )

    parser.add_argument(
        "--scenario",
        choices=["all"] + list(SCENARIOS),
        default="all"
    )

    parser.add_argument(
        "--batch-size",
        type=int,
        default=config["simulation"]["batch_size"]
    )

    parser.add_argument(
        "--seed",
        type=int,
        default=config["project"]["random_state"]
    )

    args = parser.parse_args()

    print("=" * 65)

    print("DRIFTGUARD AI - PRODUCTION DRIFT SIMULATION")

    print("=" * 65)

    if args.scenario == "all":

        run_all_scenarios(
            args.batch_size,
            args.seed
        )

    else:

        batch, report = run_scenario(
            scenario=args.scenario,
            batch_size=args.batch_size,
            seed=args.seed
        )

        print_scenario_summary(report)

        batch_path, report_path = (
            save_scenario_results(batch, report)
        )

        print("\nSaved files:")

        print(batch_path.relative_to(ROOT_DIR))

        print(report_path.relative_to(ROOT_DIR))

    print("\n" + "=" * 65)

    print("SIMULATION COMPLETED SUCCESSFULLY")

    print("=" * 65)


if __name__ == "__main__":
    main()
