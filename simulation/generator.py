import numpy as np
import pandas as pd

from ml.preprocessing import (
    ROOT_DIR,
    load_config,
    clean_data
)


SCENARIOS = {
    "normal": {
        "description": "Unmodified production data",
        "affected_features": []
    },
    "mild_numerical": {
        "description": "Small increase in monthly charges",
        "affected_features": ["MonthlyCharges"]
    },
    "severe_numerical": {
        "description": "Large increase in monthly charges",
        "affected_features": ["MonthlyCharges"]
    },
    "categorical": {
        "description": "Shift towards month-to-month contracts",
        "affected_features": ["Contract"]
    },
    "mixed": {
        "description": "Combined numerical and categorical drift",
        "affected_features": [
            "MonthlyCharges",
            "tenure",
            "Contract"
        ]
    },
    "unseen_category": {
        "description": "Previously unseen payment method",
        "affected_features": ["PaymentMethod"]
    }
}


def load_production_data(config=None):

    if config is None:
        config = load_config()

    production_path = (
        ROOT_DIR
        / config["data"]["processed_dir"]
        / "production.csv"
    )

    df = pd.read_csv(production_path)

    return clean_data(df)


def generate_batch(
    scenario="normal",
    batch_size=None,
    seed=None,
    config=None
):

    if config is None:
        config = load_config()

    if scenario not in SCENARIOS:
        raise ValueError(
            f"Unknown scenario: {scenario}. "
            f"Available scenarios: {list(SCENARIOS)}"
        )

    if batch_size is None:
        batch_size = config["simulation"]["batch_size"]

    if seed is None:
        seed = config["project"]["random_state"]

    min_batch_size = config["monitoring"]["min_batch_size"]

    if batch_size < min_batch_size:
        raise ValueError(
            f"Batch size must be at least {min_batch_size}."
        )

    production_df = load_production_data(config)

    if batch_size > len(production_df):
        raise ValueError(
            f"Batch size cannot exceed {len(production_df)}."
        )

    rng = np.random.default_rng(seed)

    batch = production_df.sample(
        n=batch_size,
        random_state=seed,
        replace=False
    ).reset_index(drop=True).copy()

    if scenario == "normal":
        pass

    elif scenario == "mild_numerical":

        batch["MonthlyCharges"] = (
            batch["MonthlyCharges"] * 1.10
        ).round(2)

    elif scenario == "severe_numerical":

        batch["MonthlyCharges"] = (
            batch["MonthlyCharges"] * 1.60
        ).round(2)

    elif scenario == "categorical":

        indices = rng.choice(
            len(batch),
            size=int(len(batch) * 0.80),
            replace=False
        )

        batch.loc[
            indices, "Contract"
        ] = "Month-to-month"

    elif scenario == "mixed":

        batch["MonthlyCharges"] = (
            batch["MonthlyCharges"] * 1.40
        ).round(2)

        batch["tenure"] = (
            batch["tenure"] * 0.50
        ).round().astype(int)

        indices = rng.choice(
            len(batch),
            size=int(len(batch) * 0.70),
            replace=False
        )

        batch.loc[
            indices, "Contract"
        ] = "Month-to-month"

    elif scenario == "unseen_category":

        indices = rng.choice(
            len(batch),
            size=int(len(batch) * 0.30),
            replace=False
        )

        batch.loc[
            indices, "PaymentMethod"
        ] = "Digital wallet"

    # Remove labels from modified synthetic records.
    # Original labels may no longer be valid after modification.
    target = config["data"]["target"]

    if scenario != "normal":
        batch = batch.drop(columns=[target], errors="ignore")

    return batch


def get_scenario_information(scenario):

    if scenario not in SCENARIOS:
        raise ValueError(f"Unknown scenario: {scenario}")

    return {
        "scenario": scenario,
        **SCENARIOS[scenario]
    }
