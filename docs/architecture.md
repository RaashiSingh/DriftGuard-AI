# DriftGuard AI — System Architecture

## 1. Design objective

Detect silent changes in a deployed classifier's inputs and outputs, measure performance when labels exist, reject invalid batches and provide inspectable monitoring reports. The implementation is a local, batch-oriented prototype with independently testable layers.

## 2. Component boundaries

```mermaid
flowchart LR
    subgraph Offline[Offline model preparation]
        A[Raw dataset] --> B[Preprocessing]
        B --> C[Training]
        C --> D[Model artifact]
        B --> E[Reference data]
        D --> F[Baseline builder]
        E --> F
    end
    subgraph Runtime[Monitoring runtime]
        G[Simulation or custom records] --> H[FastAPI]
        H --> I[Quality gate]
        I -->|Valid| J[Monitoring engine]
        D --> J
        F --> J
        J --> K[Report and alerts]
        I -->|Blocked| K
        K --> L[(SQLite)]
        K --> H
    end
    M[Streamlit dashboard] <--> H
    N[Benchmark runner] <--> H
```

| Component | Responsibility |
|---|---|
| `ml/preprocessing.py` | Cleaning, feature schema, stratified partitions and preprocessing pipeline |
| `ml/train.py` | Cross-validation, model selection, fitting and metadata |
| `monitoring/baseline.py` | Reference feature distributions, prediction profiles and metrics |
| `monitoring/statistics.py` | PSI, KS, chi-square and multiple-testing utilities |
| `monitoring/drift_detector.py` | Feature and prediction drift detection |
| `monitoring/data_quality.py` | Batch integrity checks |
| `monitoring/performance.py` | Label-dependent performance evaluation |
| `monitoring/alerts.py` | Alert generation and severity summaries |
| `monitoring/engine.py` | Unified monitoring orchestration |
| `simulation/generator.py` | Reproducible distribution-shift scenarios |
| `monitoring/run_engine.py` | Scenario batch construction, including invalid and degraded-label cases |
| `backend/main.py`, `backend/schemas.py` | HTTP interface and input validation |
| `backend/database.py` | SQLite persistence and query functions |
| `dashboard/` | API client, visual components and six workspaces |
| `evaluation/` | Experiment orchestration, scoring and reporting |

## 3. Data and model lifecycle

The raw dataset is cleaned before stratified splitting into 4,225 training, 1,409 reference and 1,409 production-pool records. Model selection uses five-fold cross-validation on the training partition. Preprocessing is fitted as part of the model pipeline, not on incoming production data. The reference partition provides comparison distributions and classifier metrics; the production pool supplies simulated batches.

The serialized model and metadata live under `artifacts/`. Reference data and profiles live under `data/reference/`. Generated artifacts are rebuilt locally rather than committed.

## 4. Request lifecycle

```mermaid
sequenceDiagram
    participant Client as Dashboard or API client
    participant API as FastAPI
    participant Engine as Monitoring engine
    participant DB as SQLite
    Client->>API: POST /simulate or /monitor
    API->>API: Validate request and construct batch
    API->>Engine: Analyze batch
    Engine->>Engine: Check data quality
    alt Blocking quality issue
        Engine->>Engine: Create blocked report and alerts
    else Valid batch
        Engine->>Engine: Compare feature and prediction distributions
        Engine->>Engine: Evaluate performance if labels exist
        Engine->>Engine: Assemble verdict and alerts
    end
    opt persist is true
        Engine->>DB: Save monitoring run and alerts
    end
    Engine-->>API: Monitoring report
    API-->>Client: JSON response
```

A completed monitoring run may still have a critical verdict: processing status and monitoring severity are different concepts. A blocked run indicates that normal downstream monitoring was prevented by a quality issue.

## 5. Statistical and operational decisions

Numerical features are compared using reference bins for PSI and empirical distributions for KS testing. Categorical features use aligned category frequencies for PSI and chi-square testing. The statistical utilities include Benjamini–Hochberg correction. Default PSI thresholds are 0.10 and 0.25, with a minimum batch size of 100 and a configured performance-drop threshold of 0.05. See `config.yaml` for the active configuration.

Prediction drift is measured separately from input drift. Performance comparisons require ground-truth labels; missing labels do not imply stable performance. The simulator removes original labels from shifted batches where those labels would no longer be reliable, and includes a separate synthetic performance-degradation scenario.

## 6. Persistence and interfaces

SQLite stores monitoring reports and alerts for history retrieval, aggregate summaries and severity filtering. JSON and CSV support portable reports and benchmark analysis. The dashboard communicates with FastAPI through HTTPX instead of duplicating monitoring logic. The API is served locally on port 8000; Streamlit uses port 8501.

## 7. Validation architecture

The pytest suite covers statistical utilities, preprocessing, simulation, monitoring, evaluation, database and API behaviour. The benchmark runner uses the API with persistence disabled, scoring nine scenarios across four batch sizes and five seeds. It records scenario outcomes, feature confusion counts and request latency. The recorded full run completed 180 experiments without execution errors and left the monitoring database unchanged.

## 8. Design trade-offs

Local SQLite and batch requests minimize infrastructure cost and complexity. The system does not implement continuous ingestion, automatic retraining, distributed monitoring or production authentication. Fixed thresholds make behaviour reproducible but can over-alert on small normal batches; 11 of 20 normal benchmark batches triggered false alarms. Future work should evaluate adaptive thresholds on independent data, add temporal confirmation and expand deployment safeguards.

Return to the [project README](../README.md).
