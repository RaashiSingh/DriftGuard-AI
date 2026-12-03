# DriftGuard AI — Experimental Evaluation

## Experiment configuration

- Mode: full
- Model: random_forest
- Timestamp: 2026-12-03T10:20:24.931366+00:00
- Batch sizes: [100, 250, 500, 1000]
- Random seeds: [42, 123, 202, 456, 789]
- Total experiments: 180

## Executive summary

| Metric | Result |
|---|---:|
| Completed experiments | 180 |
| Passed experiments | 169 |
| Missed experiments | 11 |
| Execution errors | 0 |
| Completion rate | 100.00% |
| Overall pass rate | 93.89% |
| Scenario detection rate | 100.00% |
| Normal false alarm rate | 55.00% |
| Data quality protection | 100.00% |

## Scenario-level evaluation

| Scenario | Completed | Passed | Missed | Errors | Pass rate |
|---|---:|---:|---:|---:|---:|
| normal | 20 | 9 | 11 | 0 | 45.00% |
| mild_numerical | 20 | 20 | 0 | 0 | 100.00% |
| severe_numerical | 20 | 20 | 0 | 0 | 100.00% |
| categorical | 20 | 20 | 0 | 0 | 100.00% |
| mixed | 20 | 20 | 0 | 0 | 100.00% |
| unseen_category | 20 | 20 | 0 | 0 | 100.00% |
| performance_degradation | 20 | 20 | 0 | 0 | 100.00% |
| corrupted_data | 20 | 20 | 0 | 0 | 100.00% |
| missing_column | 20 | 20 | 0 | 0 | 100.00% |

## Feature-level detection metrics

| Metric | Result |
|---|---:|
| True positives | 120 |
| False positives | 24 |
| False negatives | 0 |
| True negatives | 1756 |
| Precision | 83.33% |
| Recall | 100.00% |
| F1-score | 90.91% |
| False positive rate | 1.35% |

## Batch-size sensitivity

| Batch size | Completed | Passed | Pass rate | Mean latency (ms) |
|---:|---:|---:|---:|---:|
| 100 | 45 | 40 | 88.89% | 417.61 |
| 250 | 45 | 41 | 91.11% | 429.14 |
| 500 | 45 | 43 | 95.56% | 449.35 |
| 1000 | 45 | 45 | 100.00% | 484.90 |

## API latency

| Metric | Milliseconds |
|---|---:|
| Mean | 445.25 |
| Median | 465.46 |
| P95 | 625.74 |
| Minimum | 224.44 |
| Maximum | 742.07 |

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
