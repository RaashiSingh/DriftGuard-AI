from contextlib import asynccontextmanager
from typing import Literal

import logging
import pandas as pd

from fastapi import (
    FastAPI,
    HTTPException,
    Query,
    Request
)

from ml.preprocessing import load_config

from monitoring.engine import MonitoringEngine

from monitoring.run_engine import build_test_batch

from simulation.generator import SCENARIOS

from backend.schemas import (
    SimulationRequest,
    MonitoringRequest,
    HealthResponse
)

from backend.database import (
    initialize_database,
    get_database_summary,
    get_monitoring_history,
    get_monitoring_run,
    get_alerts
)


logger = logging.getLogger(__name__)

config = load_config()


@asynccontextmanager
async def lifespan(app: FastAPI):

    initialize_database()

    app.state.engine = MonitoringEngine()

    yield


app = FastAPI(
    title="DriftGuard AI",
    description=(
        "ML Model Monitoring and Drift Detection Platform. "
        "Monitor data drift, prediction drift, model "
        "performance and data quality."
    ),
    version=config["project"]["version"],
    lifespan=lifespan
)


def get_engine(request: Request):

    return request.app.state.engine


@app.get("/", tags=["System"])
def root():

    return {
        "project": "DriftGuard AI",
        "version": config["project"]["version"],
        "status": "running",
        "documentation": "/docs",
        "health": "/health"
    }


@app.get(
    "/health",
    response_model=HealthResponse,
    tags=["System"]
)
def health_check(request: Request):

    engine = get_engine(request)

    get_database_summary()

    return {
        "status": "healthy",
        "project": config["project"]["name"],
        "version": config["project"]["version"],
        "model_name": engine.baseline["model_name"],
        "database_status": "connected"
    }


@app.get("/model", tags=["Model"])
def model_information(request: Request):

    engine = get_engine(request)

    baseline = engine.baseline

    return {
        "model_name": baseline["model_name"],
        "model_version": baseline["model_version"],
        "reference_samples": baseline["reference_samples"],
        "feature_count": baseline["feature_count"],
        "numerical_features": baseline["numerical_features"],
        "categorical_features": baseline["categorical_features"],
        "prediction_threshold": baseline["prediction_threshold"],
        "reference_metrics": baseline["reference_metrics"],
        "monitoring_config": engine.settings
    }


@app.get("/scenarios", tags=["Simulation"])
def available_scenarios():

    scenarios = [
        {
            "name": name,
            **details
        }
        for name, details in SCENARIOS.items()
    ]

    scenarios.extend([
        {
            "name": "performance_degradation",
            "description": (
                "Synthetic label reversal stress test"
            ),
            "affected_features": []
        },
        {
            "name": "corrupted_data",
            "description": (
                "Missing, invalid and unseen feature values"
            ),
            "affected_features": [
                "MonthlyCharges",
                "TotalCharges",
                "tenure",
                "PaymentMethod"
            ]
        },
        {
            "name": "missing_column",
            "description": (
                "Required Contract feature removed"
            ),
            "affected_features": ["Contract"]
        }
    ])

    return {
        "total_scenarios": len(scenarios),
        "scenarios": scenarios
    }


@app.post("/simulate", tags=["Simulation"])
def simulate(
    payload: SimulationRequest,
    request: Request
):

    engine = get_engine(request)

    try:

        batch = build_test_batch(
            scenario=payload.scenario,
            batch_size=payload.batch_size,
            seed=payload.seed
        )

        report = engine.run(
            current_df=batch,
            scenario=payload.scenario,
            persist=payload.persist
        )

        return report

    except ValueError as error:

        raise HTTPException(
            status_code=400,
            detail=str(error)
        ) from error

    except Exception as error:

        logger.exception("Simulation failed")

        raise HTTPException(
            status_code=500,
            detail="Simulation processing failed."
        ) from error


@app.post("/monitor", tags=["Monitoring"])
def monitor(
    payload: MonitoringRequest,
    request: Request
):

    engine = get_engine(request)

    try:

        batch = pd.DataFrame(payload.records)

        # Preserve consistent categorical representation.
        if "SeniorCitizen" in batch.columns:

            batch["SeniorCitizen"] = (
                batch["SeniorCitizen"]
                .map(
                    lambda value: (
                        str(int(value))
                        if isinstance(value, (int, float))
                        and pd.notna(value)
                        and value in (0, 1)
                        else value
                    )
                )
            )

        report = engine.run(
            current_df=batch,
            scenario="production",
            persist=payload.persist
        )

        return report

    except ValueError as error:

        raise HTTPException(
            status_code=400,
            detail=str(error)
        ) from error

    except Exception as error:

        logger.exception("Monitoring failed")

        raise HTTPException(
            status_code=500,
            detail="Monitoring processing failed."
        ) from error


@app.get("/history", tags=["Monitoring"])
def monitoring_history(
    limit: int = Query(
        default=100,
        ge=1,
        le=1000
    )
):

    history = get_monitoring_history(limit)

    return {
        "count": len(history),
        "runs": history
    }


@app.get(
    "/history/{run_id}",
    tags=["Monitoring"]
)
def monitoring_run(run_id: str):

    report = get_monitoring_run(run_id)

    if report is None:

        raise HTTPException(
            status_code=404,
            detail="Monitoring run not found."
        )

    return report


@app.get("/alerts", tags=["Alerts"])
def monitoring_alerts(
    limit: int = Query(
        default=100,
        ge=1,
        le=1000
    ),
    severity: Literal[
        "critical", "warning"
    ] | None = None
):

    alerts = get_alerts(
        limit=limit,
        severity=severity
    )

    return {
        "count": len(alerts),
        "alerts": alerts
    }


@app.get("/summary", tags=["Monitoring"])
def database_summary():

    return get_database_summary()
