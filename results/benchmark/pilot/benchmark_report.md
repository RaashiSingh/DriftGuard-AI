# DriftGuard AI — Experimental Evaluation

## Experiment configuration

- Mode: pilot
- Model: random_forest
- Timestamp: 2026-12-03T10:14:43.260444+00:00
- Batch sizes: [500]
- Random seeds: [42]
- Total experiments: 9

## Executive summary

| Metric | Result |
|---|---:|
| Completed experiments | 9 |
| Passed experiments | 8 |
| Missed experiments | 1 |
| Execution errors | 0 |
| Completion rate | 100.00% |
| Overall pass rate | 88.89% |
| Scenario detection rate | 100.00% |
| Normal false alarm rate | 100.00% |
| Data quality protection | 100.00% |

## Scenario-level evaluation

| Scenario | Completed | Passed | Missed | Errors | Pass rate |
|---|---:|---:|---:|---:|---:|
| normal | 1 | 0 | 1 | 0 | 0.00% |
| mild_numerical | 1 | 1 | 0 | 0 | 100.00% |
| severe_numerical | 1 | 1 | 0 | 0 | 100.00% |
| categorical | 1 | 1 | 0 | 0 | 100.00% |
| mixed | 1 | 1 | 0 | 0 | 100.00% |
| unseen_category | 1 | 1 | 0 | 0 | 100.00% |
| performance_degradation | 1 | 1 | 0 | 0 | 100.00% |
| corrupted_data | 1 | 1 | 0 | 0 | 100.00% |
| missing_column | 1 | 1 | 0 | 0 | 100.00% |

## Feature-level detection metrics

| Metric | Result |
|---|---:|
| True positives | 6 |
| False positives | 0 |
| False negatives | 0 |
| True negatives | 89 |
| Precision | 100.00% |
| Recall | 100.00% |
| F1-score | 100.00% |
| False positive rate | 0.00% |

## Batch-size sensitivity

| Batch size | Completed | Passed | Pass rate | Mean latency (ms) |
|---:|---:|---:|---:|---:|
| 500 | 9 | 8 | 88.89% | 382.11 |

## API latency

| Metric | Milliseconds |
|---|---:|
| Mean | 382.11 |
| Median | 399.82 |
| P95 | 471.07 |
| Minimum | 246.00 |
| Maximum | 493.76 |

## Database isolation

- Runs before: 12
- Runs after: 12
- Database unchanged: True

## Methodology and limitations

- Experiments use held-out production simulation data.
- Drift scenarios introduce controlled synthetic changes.
- Mixed drift passes only when all intended features are detected.
- Feature metrics exclude blocked and non-feature-drift scenarios.
- Normal false alarms include statistical, performance and quality alerts.
- Modified feature batches do not retain original target labels.
- Performance degradation uses synthetic label reversal.
- Execution errors are reported separately from missed detections.
- Detection rates use successfully completed experiments.
- API latency includes local HTTP request overhead.
- Repeated samples can overlap across seeds and batch sizes.
- Results do not establish reliability on real production traffic.
- Undefined metrics are reported as N/A.
