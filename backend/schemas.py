from typing import Literal

from pydantic import BaseModel, Field, ConfigDict


ScenarioName = Literal[
    "normal",
    "mild_numerical",
    "severe_numerical",
    "categorical",
    "mixed",
    "unseen_category",
    "performance_degradation",
    "corrupted_data",
    "missing_column"
]


class SimulationRequest(BaseModel):

    model_config = ConfigDict(extra="forbid")

    scenario: ScenarioName = "normal"

    batch_size: int = Field(
        default=500,
        ge=100,
        le=1409
    )

    seed: int = Field(
        default=42,
        ge=0,
        le=4294967295
    )

    persist: bool = True


class MonitoringRequest(BaseModel):

    model_config = ConfigDict(extra="forbid")

    records: list[
        dict[str, str | int | float | bool | None]
    ] = Field(
        min_length=1,
        max_length=10000
    )

    persist: bool = True


class HealthResponse(BaseModel):

    status: str

    project: str

    version: str

    model_name: str

    database_status: str
