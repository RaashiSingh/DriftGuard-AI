import json
from datetime import datetime, timezone

import numpy as np
import pandas as pd

from ml.preprocessing import ROOT_DIR

from monitoring.run_monitoring import (
    load_monitoring_resources
)

from monitoring.performance import (
    monitor_performance
)

from monitoring.data_quality import (
    check_data_quality
)

from simulation.generator import (
    generate_batch
)


def print_performance_report(report):

    print(
        f"Performance status: "
        f"{report['status'].upper()}"
    )

    if report["status"] == "unavailable":

        print(f"Reason: {report['reason']}")

        return

    print(
        f"Labelled samples: "
        f"{report['labelled_samples']}"
    )

    rows = []

    for metric, values in report["metrics"].items():

        rows.append({
            "Metric": metric,
            "Reference": round(
                values["reference"], 4
            ),
            "Current": round(
                values["current"], 4
            ),
            "Change (pp)": round(
                values["percentage_point_change"], 2
            ),
            "Severity": values["severity"].upper()
        })

    print(
        pd.DataFrame(rows).to_string(index=False)
    )

    print(
        f"Degraded metrics: "
        f"{report['degraded_metrics']}"
    )


def print_quality_report(report):

    print(
        f"Data quality status: "
        f"{report['status'].upper()}"
    )

    print(
        f"Total rows: "
        f"{report['total_rows']}"
    )

    print(
        f"Total issues: "
        f"{len(report['issues'])}"
    )

    print(
        f"Missing columns: "
        f"{report['missing_columns']}"
    )

    if report["issues"]:

        rows = []

        for issue in report["issues"]:

            rows.append({
                "Feature": issue["feature"],
                "Issue": issue["issue_type"],
                "Count": issue["count"],
                "Rate": f"{issue['rate']:.2%}",
                "Severity": issue[
                    "severity"
                ].upper()
            })

        print(
            pd.DataFrame(rows).to_string(
                index=False
            )
        )

    else:

        print("No data quality issues detected.")


def create_corrupted_batch(batch):

    corrupted = batch.copy()

    corrupted.loc[
        corrupted.index[:50],
        "MonthlyCharges"
    ] = np.nan

    corrupted["TotalCharges"] = (
        corrupted["TotalCharges"].astype(object)
    )

    corrupted.loc[
        corrupted.index[:25],
        "TotalCharges"
    ] = "INVALID"

    corrupted.loc[
        corrupted.index[:30],
        "tenure"
    ] = -5

    corrupted.loc[
        corrupted.index[:40],
        "PaymentMethod"
    ] = "Unknown payment"

    return corrupted


def main():

    print("=" * 65)
    print("DRIFTGUARD AI - MODEL HEALTH CHECK")
    print("=" * 65)

    config, baseline, reference_df, model = (
        load_monitoring_resources()
    )

    target = config["data"]["target"]

    normal_batch = generate_batch(
        scenario="normal",
        batch_size=500,
        seed=42
    )

    print("\n1. NORMAL BATCH PERFORMANCE")

    normal_performance = monitor_performance(
        model,
        normal_batch,
        baseline,
        target=target
    )

    print_performance_report(
        normal_performance
    )

    print("\n2. NORMAL BATCH DATA QUALITY")

    normal_quality = check_data_quality(
        normal_batch,
        baseline
    )

    print_quality_report(normal_quality)

    print("\n3. SIMULATED PERFORMANCE DEGRADATION")

    degraded_batch = normal_batch.copy()

    # Artificially reverse labels for a controlled
    # performance-monitoring stress test.
    degraded_batch[target] = (
        1 - degraded_batch[target]
    )

    degraded_performance = monitor_performance(
        model,
        degraded_batch,
        baseline,
        target=target
    )

    print_performance_report(
        degraded_performance
    )

    print("\n4. UNLABELLED PRODUCTION BATCH")

    unlabelled_batch = generate_batch(
        scenario="mixed",
        batch_size=500,
        seed=42
    )

    unavailable_performance = (
        monitor_performance(
            model,
            unlabelled_batch,
            baseline,
            target=target
        )
    )

    print_performance_report(
        unavailable_performance
    )

    print("\n5. CORRUPTED DATA QUALITY TEST")

    corrupted_batch = create_corrupted_batch(
        normal_batch
    )

    corrupted_quality = check_data_quality(
        corrupted_batch,
        baseline
    )

    print_quality_report(
        corrupted_quality
    )

    print("\n6. MISSING COLUMN TEST")

    missing_column_batch = normal_batch.drop(
        columns=["Contract"]
    )

    missing_column_quality = check_data_quality(
        missing_column_batch,
        baseline
    )

    print_quality_report(
        missing_column_quality
    )

    print("\n7. VALIDATION")

    assert normal_quality["status"] == "stable"

    assert (
        degraded_performance["status"]
        == "critical"
    )

    assert (
        unavailable_performance["status"]
        == "unavailable"
    )

    assert (
        corrupted_quality["status"]
        == "critical"
    )

    assert (
        missing_column_quality["status"]
        == "critical"
    )

    assert (
        "Contract"
        in missing_column_quality["missing_columns"]
    )

    print("All health check validations passed.")

    report = {
        "timestamp": datetime.now(
            timezone.utc
        ).isoformat(),
        "model_name": baseline["model_name"],
        "normal_performance": normal_performance,
        "normal_quality": normal_quality,
        "synthetic_label_reversal_test": (
            degraded_performance
        ),
        "unlabelled_performance": (
            unavailable_performance
        ),
        "corrupted_quality": corrupted_quality,
        "missing_column_quality": (
            missing_column_quality
        )
    }

    results_dir = ROOT_DIR / "results"

    results_dir.mkdir(
        parents=True,
        exist_ok=True
    )

    output_path = (
        results_dir / "health_check_report.json"
    )

    with open(
        output_path,
        "w",
        encoding="utf-8"
    ) as file:

        json.dump(
            report,
            file,
            indent=4,
            allow_nan=False
        )

    print("\n8. SAVED REPORT")

    print(output_path.relative_to(ROOT_DIR))

    print("\n" + "=" * 65)
    print("MODEL HEALTH CHECK COMPLETED SUCCESSFULLY")
    print("=" * 65)


if __name__ == "__main__":
    main()
