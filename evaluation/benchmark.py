
import argparse
import json
import time
from datetime import datetime, timezone
from itertools import product

import numpy as np
import pandas as pd

from ml.preprocessing import ROOT_DIR
from dashboard.api_client import (
    get_health,
    get_summary,
    run_simulation
)
from evaluation.metrics import (
    EXPECTED_FEATURES,
    evaluate_run,
    calculate_feature_metrics,
    safe_divide
)


SCENARIOS = list(EXPECTED_FEATURES)

BATCH_SIZES = [100, 250, 500, 1000]

SEEDS = [42, 123, 202, 456, 789]


def summarize_results(rows):
    successful = [
        row for row in rows if not row.get("error")
    ]

    errors = [
        row for row in rows if row.get("error")
    ]

    passed = [
        row for row in successful if row["passed"]
    ]

    normal = [
        row for row in successful
        if row["scenario"] == "normal"
    ]

    anomalous = [
        row for row in successful
        if row["scenario"] != "normal"
    ]

    quality = [
        row for row in successful
        if row["scenario"] in {
            "corrupted_data", "missing_column"
        }
    ]

    latencies = [
        row["latency_ms"] for row in successful
    ]

    scenario_summary = {}

    for scenario in SCENARIOS:
        subset = [
            row for row in successful
            if row["scenario"] == scenario
        ]

        scenario_errors = sum(
            row["scenario"] == scenario
            for row in errors
        )

        scenario_passed = sum(
            row["passed"] for row in subset
        )

        scenario_summary[scenario] = {
            "completed": len(subset),
            "passed": scenario_passed,
            "failed": len(subset) - scenario_passed,
            "errors": scenario_errors,
            "pass_rate": safe_divide(
                scenario_passed, len(subset)
            )
        }

    batch_summary = {}

    for batch_size in sorted({
        row["batch_size"] for row in rows
    }):
        subset = [
            row for row in successful
            if row["batch_size"] == batch_size
        ]

        batch_summary[str(batch_size)] = {
            "completed": len(subset),
            "passed": sum(row["passed"] for row in subset),
            "pass_rate": safe_divide(
                sum(row["passed"] for row in subset),
                len(subset)
            ),
            "mean_latency_ms": float(np.mean([
                row["latency_ms"] for row in subset
            ])) if subset else None
        }

    return {
        "total_experiments": len(rows),
        "completed_experiments": len(successful),
        "passed_experiments": len(passed),
        "failed_experiments": len(successful) - len(passed),
        "error_experiments": len(errors),
        "completion_rate": safe_divide(
            len(successful), len(rows)
        ),
        "overall_pass_rate": safe_divide(
            len(passed), len(successful)
        ),
        "scenario_detection_rate": safe_divide(
            sum(row["passed"] for row in anomalous),
            len(anomalous)
        ),
        "normal_false_alarm_rate": safe_divide(
            sum(row["false_alarm"] for row in normal),
            len(normal)
        ),
        "data_quality_protection_rate": safe_divide(
            sum(row["passed"] for row in quality),
            len(quality)
        ),
        "feature_metrics": calculate_feature_metrics(rows),
        "latency": {
            "mean_ms": float(np.mean(latencies))
                if latencies else None,
            "median_ms": float(np.median(latencies))
                if latencies else None,
            "p95_ms": float(np.percentile(latencies, 95))
                if latencies else None,
            "min_ms": min(latencies) if latencies else None,
            "max_ms": max(latencies) if latencies else None
        },
        "scenario_summary": scenario_summary,
        "batch_summary": batch_summary
    }


def save_results(rows, summary, mode):
    output_dir = ROOT_DIR / "results" / "benchmark" / mode

    output_dir.mkdir(parents=True, exist_ok=True)

    with open(
        output_dir / "benchmark_results.json",
        "w",
        encoding="utf-8"
    ) as file:
        json.dump(rows, file, indent=4, allow_nan=False)

    with open(
        output_dir / "benchmark_summary.json",
        "w",
        encoding="utf-8"
    ) as file:
        json.dump(summary, file, indent=4, allow_nan=False)

    pd.DataFrame(rows).to_csv(
        output_dir / "benchmark_results.csv",
        index=False
    )

    scenario_df = pd.DataFrame.from_dict(
        summary["scenario_summary"],
        orient="index"
    )

    scenario_df.index.name = "scenario"

    scenario_df.to_csv(
        output_dir / "scenario_summary.csv"
    )

    batch_df = pd.DataFrame.from_dict(
        summary["batch_summary"],
        orient="index"
    )

    batch_df.index.name = "batch_size"

    batch_df.to_csv(
        output_dir / "batch_summary.csv"
    )

    return output_dir


def main():
    parser = argparse.ArgumentParser()

    parser.add_argument(
        "--pilot",
        action="store_true",
        help="Run nine preliminary experiments."
    )

    args = parser.parse_args()

    mode = "pilot" if args.pilot else "full"

    batch_sizes = [500] if args.pilot else BATCH_SIZES
    seeds = [42] if args.pilot else SEEDS

    experiments = list(product(
        SCENARIOS,
        batch_sizes,
        seeds
    ))

    print("=" * 75)
    print("DRIFTGUARD AI - EXPERIMENTAL BENCHMARK")
    print("=" * 75)

    health = get_health()

    if health.get("status") != "healthy":
        raise RuntimeError("DriftGuard API is not healthy.")

    before = get_summary()

    print(f"\nMode: {mode}")
    print(f"Model: {health['model_name']}")
    print(f"Scenarios: {len(SCENARIOS)}")
    print(f"Batch sizes: {batch_sizes}")
    print(f"Seeds: {seeds}")
    print(f"Total experiments: {len(experiments)}")
    print("Database persistence: Disabled\n")

    rows = []
    benchmark_start = time.perf_counter()

    for index, experiment in enumerate(experiments, start=1):
        scenario, batch_size, seed = experiment

        start = time.perf_counter()

        try:
            report = run_simulation(
                scenario=scenario,
                batch_size=batch_size,
                seed=seed,
                persist=False
            )

            latency_ms = (
                time.perf_counter() - start
            ) * 1000

            if report["scenario"] != scenario:
                raise ValueError("Unexpected scenario returned.")

            if report["batch_size"] != batch_size:
                raise ValueError("Unexpected batch size returned.")

            row = evaluate_run(
                report,
                scenario,
                latency_ms
            )

            row["seed"] = seed

            status = "PASS" if row["passed"] else "MISS"

        except Exception as error:
            row = {
                "scenario": scenario,
                "batch_size": batch_size,
                "seed": seed,
                "passed": None,
                "feature_evaluation": False,
                "latency_ms": round(
                    (time.perf_counter() - start) * 1000,
                    3
                ),
                "error": str(error)
            }

            status = "ERROR"

        rows.append(row)

        print(
            f"[{index:03d}/{len(experiments):03d}] "
            f"{scenario:<25} "
            f"n={batch_size:<4} "
            f"seed={seed:<3} "
            f"{status:<5} "
            f"{row['latency_ms']:.1f} ms",
            flush=True
        )

        if row.get("error"):
            print(f"    Error: {row['error']}")

    elapsed = time.perf_counter() - benchmark_start

    after = get_summary()

    summary = summarize_results(rows)

    summary["experiment_metadata"] = {
        "mode": mode,
        "timestamp": datetime.now(timezone.utc).isoformat(),
        "model_name": health["model_name"],
        "project_version": health["version"],
        "batch_sizes": batch_sizes,
        "seeds": seeds,
        "elapsed_seconds": round(elapsed, 3),
        "database_runs_before": before["total_runs"],
        "database_runs_after": after["total_runs"],
        "database_unchanged": (
            before["total_runs"] == after["total_runs"]
            and before["total_alerts"] == after["total_alerts"]
        )
    }

    output_dir = save_results(rows, summary, mode)

    print("\n" + "=" * 75)
    print("BENCHMARK SUMMARY")
    print("=" * 75)

    print(f"Experiments: {summary['total_experiments']}")
    print(f"Completed: {summary['completed_experiments']}")
    print(f"Passed: {summary['passed_experiments']}")
    print(f"Missed: {summary['failed_experiments']}")
    print(f"Errors: {summary['error_experiments']}")

    for key in [
        "overall_pass_rate",
        "scenario_detection_rate",
        "normal_false_alarm_rate",
        "data_quality_protection_rate"
    ]:
        value = summary[key]

        formatted = (
            f"{value:.2%}" if value is not None else "N/A"
        )

        print(f"{key}: {formatted}")

    print(f"\nElapsed time: {elapsed:.2f} seconds")

    print(
        "Database unchanged:",
        summary["experiment_metadata"]["database_unchanged"]
    )

    print(f"Results saved to: {output_dir}")

    if summary["error_experiments"]:
        print("\nBENCHMARK COMPLETED WITH EXECUTION ERRORS")
    else:
        print("\nBENCHMARK COMPLETED SUCCESSFULLY")

    print("=" * 75)


if __name__ == "__main__":
    main()
