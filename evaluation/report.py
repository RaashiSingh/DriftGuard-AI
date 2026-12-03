
import argparse
import json

from ml.preprocessing import ROOT_DIR


def percentage(value):
    return f"{value:.2%}" if value is not None else "N/A"


def number(value):
    return f"{value:.2f}" if value is not None else "N/A"


def generate_report(mode):
    output_dir = ROOT_DIR / "results" / "benchmark" / mode

    summary_path = output_dir / "benchmark_summary.json"

    if not summary_path.exists():
        raise FileNotFoundError(
            "Run the benchmark before generating the report."
        )

    with open(summary_path, encoding="utf-8") as file:
        summary = json.load(file)

    metadata = summary["experiment_metadata"]
    feature = summary["feature_metrics"]
    latency = summary["latency"]

    lines = [
        "# DriftGuard AI — Experimental Evaluation",
        "",
        "## Experiment configuration",
        "",
        f"- Mode: {metadata['mode']}",
        f"- Model: {metadata['model_name']}",
        f"- Timestamp: {metadata['timestamp']}",
        f"- Batch sizes: {metadata['batch_sizes']}",
        f"- Random seeds: {metadata['seeds']}",
        f"- Total experiments: {summary['total_experiments']}",
        "",
        "## Executive summary",
        "",
        "| Metric | Result |",
        "|---|---:|",
        f"| Completed experiments | {summary['completed_experiments']} |",
        f"| Passed experiments | {summary['passed_experiments']} |",
        f"| Missed experiments | {summary['failed_experiments']} |",
        f"| Execution errors | {summary['error_experiments']} |",
        f"| Completion rate | {percentage(summary['completion_rate'])} |",
        f"| Overall pass rate | {percentage(summary['overall_pass_rate'])} |",
        f"| Scenario detection rate | {percentage(summary['scenario_detection_rate'])} |",
        f"| Normal false alarm rate | {percentage(summary['normal_false_alarm_rate'])} |",
        f"| Data quality protection | {percentage(summary['data_quality_protection_rate'])} |",
        "",
        "## Scenario-level evaluation",
        "",
        "| Scenario | Completed | Passed | Missed | Errors | Pass rate |",
        "|---|---:|---:|---:|---:|---:|"
    ]

    for scenario, result in summary["scenario_summary"].items():
        lines.append(
            f"| {scenario} "
            f"| {result['completed']} "
            f"| {result['passed']} "
            f"| {result['failed']} "
            f"| {result['errors']} "
            f"| {percentage(result['pass_rate'])} |"
        )

    lines.extend([
        "",
        "## Feature-level detection metrics",
        "",
        "| Metric | Result |",
        "|---|---:|",
        f"| True positives | {feature['true_positives']} |",
        f"| False positives | {feature['false_positives']} |",
        f"| False negatives | {feature['false_negatives']} |",
        f"| True negatives | {feature['true_negatives']} |",
        f"| Precision | {percentage(feature['precision'])} |",
        f"| Recall | {percentage(feature['recall'])} |",
        f"| F1-score | {percentage(feature['f1_score'])} |",
        f"| False positive rate | {percentage(feature['false_positive_rate'])} |",
        "",
        "## Batch-size sensitivity",
        "",
        "| Batch size | Completed | Passed | Pass rate | Mean latency (ms) |",
        "|---:|---:|---:|---:|---:|"
    ])

    for batch_size, result in summary["batch_summary"].items():
        lines.append(
            f"| {batch_size} "
            f"| {result['completed']} "
            f"| {result['passed']} "
            f"| {percentage(result['pass_rate'])} "
            f"| {number(result['mean_latency_ms'])} |"
        )

    lines.extend([
        "",
        "## API latency",
        "",
        "| Metric | Milliseconds |",
        "|---|---:|",
        f"| Mean | {number(latency['mean_ms'])} |",
        f"| Median | {number(latency['median_ms'])} |",
        f"| P95 | {number(latency['p95_ms'])} |",
        f"| Minimum | {number(latency['min_ms'])} |",
        f"| Maximum | {number(latency['max_ms'])} |",
        "",
        "## Database isolation",
        "",
        f"- Runs before: {metadata['database_runs_before']}",
        f"- Runs after: {metadata['database_runs_after']}",
        f"- Database unchanged: {metadata['database_unchanged']}",
        "",
        "## Methodology and limitations",
        "",
        "- Experiments use held-out production simulation data.",
        "- Drift scenarios introduce controlled synthetic changes.",
        "- Mixed drift passes only when all intended features are detected.",
        "- Feature metrics exclude blocked and non-feature-drift scenarios.",
        "- Normal false alarms include statistical, performance and quality alerts.",
        "- Modified feature batches do not retain original target labels.",
        "- Performance degradation uses synthetic label reversal.",
        "- Execution errors are reported separately from missed detections.",
        "- Detection rates use successfully completed experiments.",
        "- API latency includes local HTTP request overhead.",
        "- Repeated samples can overlap across seeds and batch sizes.",
        "- Results do not establish reliability on real production traffic.",
        "- Undefined metrics are reported as N/A.",
        ""
    ])

    report_path = output_dir / "benchmark_report.md"

    report_path.write_text(
        "\n".join(lines),
        encoding="utf-8"
    )

    print(f"Report generated: {report_path}")


def main():
    parser = argparse.ArgumentParser()

    parser.add_argument(
        "--pilot",
        action="store_true"
    )

    args = parser.parse_args()

    generate_report(
        "pilot" if args.pilot else "full"
    )


if __name__ == "__main__":
    main()
