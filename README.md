# DriftGuard AI

### ML Model Monitoring & Drift Detection Platform

**Trust your model. Verify its behaviour.**

![Python](https://img.shields.io/badge/Python-3.11-3776AB?logo=python&logoColor=white)
![FastAPI](https://img.shields.io/badge/FastAPI-REST_API-009688?logo=fastapi&logoColor=white)
![Streamlit](https://img.shields.io/badge/Streamlit-Dashboard-FF4B4B?logo=streamlit&logoColor=white)
![scikit-learn](https://img.shields.io/badge/scikit--learn-ML-F7931E?logo=scikitlearn&logoColor=white)
![Tests](https://img.shields.io/badge/Local_tests-78_passed-658D39)
![Version](https://img.shields.io/badge/Version-1.0.0-394139)
[![CI](https://github.com/RaashiSingh/DriftGuard-AI/actions/workflows/ci.yml/badge.svg?branch=main)](https://github.com/RaashiSingh/DriftGuard-AI/actions/workflows/ci.yml)

DriftGuard AI is an end-to-end ML observability prototype that detects changes in incoming data, prediction distributions, model performance and data quality. It combines statistical monitoring, a trained churn classifier, a REST API, persistent incident history and an interactive dashboard in one reproducible system.

[Architecture](docs/architecture.md) · [Quick start](#quick-start) · [Benchmark results](#experimental-evaluation) · [Dashboard](#dashboard) · [API](#rest-api)

![DriftGuard AI command centre](docs/screenshots/01-command-centre.png)

## Why DriftGuard AI?

A deployed machine learning model can become unreliable without throwing an exception. Customer behaviour changes, input distributions shift, new categories appear and the relationship between features and outcomes may evolve. An API health check alone cannot detect these problems.

DriftGuard AI addresses this gap by comparing incoming batches against a held-out reference population, identifying affected features, monitoring prediction behaviour and producing actionable alerts. When ground-truth labels are available, it also measures changes in predictive performance.

The demonstration uses customer churn prediction, but the monitoring architecture illustrates a broader ML engineering problem: maintaining visibility into model behaviour after deployment.

## Project highlights

| Result | Observed value |
|---|---:|
| Reference model ROC-AUC | 85.50% |
| Input features monitored | 19 |
| Benchmark experiments completed | 180 |
| Simulated anomalous scenarios meeting detection criteria | 160/160 (100%) |
| Feature-level detection F1 | 90.91% |
| Invalid simulated batches blocked | 40/40 (100%) |
| Mean local monitoring latency | 445.25 ms |
| Automated tests passed locally | 78/78 |

These are results from a controlled local experiment, not guarantees for unseen production workloads. Normal-batch false alarms remain an important limitation (11/20); see the evaluation below.

## Core capabilities

| Capability | Implementation |
|---|---|
| Feature drift | Numerical and categorical distribution comparisons using PSI, KS and chi-square tests |
| Prediction drift | Monitoring predicted probabilities and predicted churn rates |
| Performance monitoring | Accuracy, precision, recall, F1 and ROC-AUC comparisons when labels are available |
| Data quality | Missing features, invalid values, unseen categories and batch-size checks |
| Incident management | Severity classification, recommendations, alert filtering and persistent history |
| Production simulation | Nine controlled scenarios with configurable batch sizes and seeds |
| Custom batch monitoring | CSV upload through the dashboard or JSON records through the API |
| Reproducible evaluation | Benchmark runner, feature-level metrics, latency measurement and exported reports |
| Software quality | Unit, integration and API tests; GitHub Actions workflow configuration |

## System architecture

```mermaid
flowchart TD
    A[IBM Telco Customer Churn dataset] --> B[Cleaning and stratified split]
    B --> C[Training partition: 60%]
    B --> D[Reference partition: 20%]
    B --> E[Production pool: 20%]
    C --> F[Model selection and training]
    F --> G[Serialized ML pipeline]
    D --> H[Reference profiles and metrics]
    G --> H
    E --> I[Scenario simulator]
    J[Custom CSV or JSON batch] --> K[FastAPI]
    I --> K
    K --> L[Data quality gate]
    L -->|Valid batch| M[Monitoring engine]
    G --> M
    H --> M
    M --> N[Feature and prediction drift]
    M --> O[Performance when labels exist]
    L -->|Blocked batch| P[Report and alerts]
    N --> P
    O --> P
    P --> Q[(SQLite history)]
    P --> K
    K --> R[Streamlit and Plotly dashboard]
    S[Benchmark runner] --> K
```

The model pipeline, monitoring engine, API and dashboard are separate modules. This separation makes it possible to test statistical logic independently of the user interface and reuse monitoring through API requests.

See [architecture documentation](docs/architecture.md) for component responsibilities and data flow.

## Technology stack

| Layer | Technologies | Purpose |
|---|---|---|
| Language | Python 3.11 | ML, monitoring, backend and evaluation |
| Data engineering | Pandas, NumPy | Cleaning, feature handling, batch simulation and numerical operations |
| Machine learning | scikit-learn | Preprocessing pipelines, cross-validation, Logistic Regression and Random Forest |
| Statistical monitoring | SciPy, NumPy | Distribution tests, PSI and statistical significance analysis |
| Model persistence | Joblib | Serialized fitted preprocessing and classifier pipeline |
| Backend | FastAPI, Pydantic, Uvicorn | REST endpoints, request validation and ASGI serving |
| API communication | HTTPX | Dashboard client and API integration |
| Frontend | Streamlit, Plotly, CSS | Interactive observability dashboard and visual diagnostics |
| Storage | SQLite, JSON, CSV | Monitoring history, reference profiles, model metadata and reports |
| Configuration | YAML, PyYAML | Centralized model, monitoring and simulation settings |
| Testing and CI | pytest, GitHub Actions | Automated validation and repeatable build workflow |
| Version control | Git, GitHub | Source control and project distribution |

The application runs locally without paid APIs or hosted inference services.

## Machine learning pipeline

The IBM Telco Customer Churn dataset contains 7,043 records. Customer identifiers are removed, blank `TotalCharges` values are handled, and the target is encoded as a binary churn label. The cleaned dataset has 19 input features and one target.

| Partition | Records | Purpose |
|---|---:|---|
| Training | 4,225 | Cross-validation and fitting |
| Reference | 1,409 | Baseline distributions and performance |
| Production simulation pool | 1,409 | Held-out incoming batch simulation |

The preprocessing pipeline uses median imputation and standardization for numerical features, and most-frequent imputation and one-hot encoding for categorical features. Unknown categories are handled by the encoder, while the monitoring layer can flag them.

Logistic Regression and Random Forest are compared using five-fold stratified cross-validation with ROC-AUC as the selection metric. Random Forest was selected in the recorded run. The fitted pipeline is saved using Joblib.

### Reference model performance

| Metric | Value |
|---|---:|
| Accuracy | 77.15% |
| Precision | 54.89% |
| Recall | 78.07% |
| F1 score | 64.46% |
| ROC-AUC | 85.50% |

These are reference-set classifier metrics, distinct from the monitoring engine's feature-detection metrics.

## Monitoring methodology

- **Population Stability Index (PSI):** compares reference and current proportions across numerical bins or categorical values. PSI is calculated as the sum of `(current - reference) * log(current / reference)`, with smoothing for zero proportions.
- **Kolmogorov–Smirnov test:** compares numerical empirical distributions.
- **Chi-square test:** assesses differences in categorical frequency distributions.
- **Benjamini–Hochberg correction:** supports multiple-hypothesis testing across monitored features.
- **Prediction monitoring:** compares the distribution of predicted probabilities and summarizes changes in predicted churn rates.
- **Performance monitoring:** compares current labelled-batch metrics with reference metrics. Without labels, performance is reported as unavailable rather than inferred from drift.
- **Data quality gate:** prevents invalid batches from proceeding through normal monitoring when blocking conditions are detected.

Default PSI bands are stable below 0.10, warning from 0.10 to below 0.25, and critical at 0.25 or above. Statistical significance, data quality and performance checks provide additional evidence; PSI bands alone are not proof of model failure. Configuration is maintained in `config.yaml`.

## Dashboard

The dashboard uses a custom Obsidian & Citrus visual theme and six monitoring workspaces.

### Drift Laboratory

Run controlled distribution shifts, choose a batch size and seed, and inspect the monitoring verdict.

![Drift Laboratory](docs/screenshots/02-drift-laboratory.png)

### Feature and prediction intelligence

Inspect individual feature PSI values and prediction drift diagnostics. In the recorded mixed scenario, tenure, MonthlyCharges and Contract were flagged, with prediction PSI approximately 0.3137.

![Feature drift chart](docs/screenshots/03-feature-drift.png)

![Prediction drift diagnostics](docs/screenshots/04-prediction-drift.png)

<details>
<summary><strong>Explore the remaining dashboard workspaces</strong></summary>

### Incident Centre

Filter alerts by severity and inspect recommended actions.

![Incident Centre](docs/screenshots/05-incident-centre.png)

### Monitoring Timeline

Inspect persisted runs and historical alert activity.

![Monitoring Timeline](docs/screenshots/06-monitoring-timeline.png)

### Production Monitor

Upload custom CSV batches, inspect the expected schema and download monitoring reports.

![Production Monitor](docs/screenshots/07-production-monitor.png)

### Model Registry

Inspect active model metadata, reference metrics and monitoring settings.

![Model Registry](docs/screenshots/08-model-registry.png)

</details>

## REST API

FastAPI exposes ten application endpoints, with interactive Swagger documentation at `http://127.0.0.1:8000/docs`.

| Method | Endpoint | Purpose |
|---|---|---|
| GET | `/` | Application information |
| GET | `/health` | Service and database health |
| GET | `/model` | Model metadata and reference metrics |
| GET | `/scenarios` | Available simulation scenarios |
| POST | `/simulate` | Run a controlled monitoring experiment |
| POST | `/monitor` | Monitor custom JSON records |
| GET | `/history` | List persisted monitoring runs |
| GET | `/history/{run_id}` | Retrieve an individual report |
| GET | `/summary` | Aggregate database statistics |
| GET | `/alerts` | Retrieve and filter alerts |

![Swagger API documentation](docs/screenshots/09-api-documentation.png)

Example request (PowerShell):

```powershell
$body = @{
    scenario = 'mixed'
    batch_size = 500
    seed = 42
    persist = $false
} | ConvertTo-Json
Invoke-RestMethod -Uri http://127.0.0.1:8000/simulate -Method Post -ContentType 'application/json' -Body $body
```

The `persist` option allows exploratory runs without modifying monitoring history.

## Experimental evaluation

The full benchmark executes **9 scenarios × 4 batch sizes × 5 seeds = 180 experiments** against the local API. Batch sizes are 100, 250, 500 and 1,000; seeds are 42, 123, 202, 456 and 789. Benchmark requests use `persist=false`.

| Scenario | Expected behaviour | Passed / total |
|---|---|---:|
| Normal | No monitoring alert | 9/20 |
| Mild numerical drift | Detect MonthlyCharges | 20/20 |
| Severe numerical drift | Detect MonthlyCharges | 20/20 |
| Categorical drift | Detect Contract | 20/20 |
| Mixed drift | Detect MonthlyCharges, tenure and Contract | 20/20 |
| Unseen category | Flag unseen PaymentMethod | 20/20 |
| Performance degradation | Flag degraded labelled-batch performance | 20/20 |
| Corrupted data | Block invalid batch | 20/20 |
| Missing column | Block invalid batch | 20/20 |

### Overall results

| Metric | Result |
|---|---:|
| Completed experiments | 180/180 |
| Overall pass rate | 93.89% (169/180) |
| Anomalous scenario detection rate | 100% (160/160) |
| Normal-batch false-alarm rate | 55% (11/20) |
| Invalid batch protection | 100% (40/40) |
| Execution errors | 0 |
| Mean latency | 445.25 ms |
| Median latency | 465.46 ms |
| 95th percentile latency | 625.74 ms |

### Feature-level detection

Across 100 eligible feature-evaluation runs (1,900 feature decisions), the detector produced 120 true positives, 24 false positives, zero false negatives and 1,756 true negatives.

| Precision | Recall | F1 | False-positive rate | Accuracy |
|---:|---:|---:|---:|---:|
| 83.33% | 100% | 90.91% | 1.35% | 98.74% |

Ground truth here means intentionally shifted features; additional detected features may reflect correlated changes. Scenario success does not require zero extra feature flags.

### Batch-size sensitivity

| Batch size | Passed / total | Normal false alarms | Mean latency |
|---:|---:|---:|---:|
| 100 | 40/45 | 5/5 | 417.61 ms |
| 250 | 41/45 | 4/5 | 429.14 ms |
| 500 | 43/45 | 2/5 | 449.35 ms |
| 1,000 | 45/45 | 0/5 | 484.90 ms |

The observed normal-batch false alarms decreased with larger batches. This suggests sensitivity to sampling variation, but the small number of seeds and shared production pool limit generalization. The thresholds were retained rather than tuned against these benchmark results.

The benchmark left the monitoring database unchanged. See the [full benchmark report](results/benchmark/full/benchmark_report.md) and [machine-readable summary](results/benchmark/full/benchmark_summary.json).

## Quick start

Prerequisites: Git, Python 3.11 and internet access for dependencies and the public dataset. Run commands from the repository root. On Windows, use PowerShell.

### 1. Set up the environment

Clone this repository using its GitHub Code button, then enter the cloned directory.

```powershell
py -3.11 -m venv .venv
.\.venv\Scripts\Activate.ps1
python -m pip install --upgrade pip
python -m pip install -r requirements.txt
```

On Linux/macOS, use `python3.11 -m venv .venv` and `source .venv/bin/activate` instead.

### 2. Download the dataset and build model artifacts

```powershell
New-Item -ItemType Directory -Force data/raw | Out-Null
Invoke-WebRequest -Uri 'https://raw.githubusercontent.com/IBM/telco-customer-churn-on-icp4d/master/data/Telco-Customer-Churn.csv' -OutFile 'data/raw/telco_churn.csv'
python -m ml.preprocessing
python -m ml.train
python -m monitoring.baseline
```

On Linux/macOS, use `mkdir -p data/raw` and `curl -fL 'https://raw.githubusercontent.com/IBM/telco-customer-churn-on-icp4d/master/data/Telco-Customer-Churn.csv' -o data/raw/telco_churn.csv` for the download, followed by the same Python commands.

Generated datasets and fitted model artifacts are intentionally excluded from Git. Rebuild them before starting the service or running tests.

### 3. Start the backend (terminal 1)

```bash
python -m uvicorn backend.main:app --host 127.0.0.1 --port 8000
```

### 4. Start the dashboard (terminal 2)

Activate the same virtual environment in a second terminal, then run:

```bash
python -m streamlit run dashboard/app.py
```

Open the dashboard at `http://127.0.0.1:8501` and API documentation at `http://127.0.0.1:8000/docs`.

### 5. Run tests and reproduce experiments (terminal 3)

```bash
python -m pytest
python -m evaluation.benchmark --pilot
python -m evaluation.report --pilot
python -m evaluation.benchmark
python -m evaluation.report
```

The benchmark requires the backend to be running. Tests require generated model and reference artifacts. Full benchmark execution time varies by machine.

## Testing and continuous integration

The local regression suite contains 78 passing tests across seven modules: preprocessing (10), statistical drift (12), simulation (15), monitoring (10), evaluation (11), database (5) and API (15). The suite covers invalid inputs, deterministic simulation, statistical calculations, alert persistence and end-to-end monitoring behaviour.

The GitHub Actions workflow is configured in `.github/workflows/ci.yml`. Cloud execution status must be verified after publication; local test success is not a claim that hosted CI has passed.

## Repository structure

```text
DriftGuard-AI/
├── .github/workflows/   # CI configuration
├── .streamlit/          # Dashboard configuration
├── artifacts/           # Generated fitted model and metadata
├── backend/             # FastAPI, schemas and SQLite persistence
├── dashboard/           # Streamlit UI, API client, charts and styles
├── data/                # Raw, processed and reference datasets
├── docs/                # Architecture and screenshots
├── evaluation/          # Benchmark runner, metrics and reporting
├── ml/                  # EDA, preprocessing and model training
├── monitoring/          # Baseline, statistics, quality, performance, alerts
├── simulation/          # Controlled incoming-data generation
├── tests/               # Automated regression suite
├── results/             # Benchmark outputs and local monitoring storage
├── config.yaml          # Central configuration
├── pytest.ini           # Test configuration
├── requirements.txt     # Dependencies
└── README.md
```

## Limitations and future work

DriftGuard AI is a batch-oriented local prototype, not a production-certified monitoring service.

- The 55% normal-batch false-alarm rate motivates sample-size-aware thresholds, confidence intervals and consecutive-batch confirmation.
- Experiments use synthetic shifts from one held-out dataset; independent datasets and real temporal drift are needed for external validation.
- Feature or prediction drift does not necessarily imply concept drift or degraded predictive accuracy. Reliable performance measurement requires labels.
- SQLite and local serving are suitable for the prototype; authentication, distributed storage, scheduled ingestion and production deployment are future work.
- The local test suite emits a Starlette/HTTPX TestClient deprecation warning; dependency compatibility should be reviewed in a future update.

## Dataset and acknowledgements

Dataset: [IBM Telco Customer Churn](https://github.com/IBM/telco-customer-churn-on-icp4d). The dataset is retrieved from its upstream repository; consult upstream terms for reuse. This project uses open-source Python libraries listed in the technology stack.

---

**DriftGuard AI — ML observability through statistical evidence, reproducible evaluation and transparent monitoring.**
