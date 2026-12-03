import os

import httpx
import pandas as pd


BASE_URL = os.getenv(
    "DRIFTGUARD_API_URL",
    "http://127.0.0.1:8000"
).rstrip("/")


class APIError(Exception):
    pass


def request_api(
    method,
    endpoint,
    params=None,
    payload=None
):

    try:

        with httpx.Client(
            base_url=BASE_URL,
            timeout=120.0
        ) as client:

            response = client.request(
                method=method,
                url=endpoint,
                params=params,
                json=payload
            )

            response.raise_for_status()

            return response.json()

    except httpx.ConnectError as error:

        raise APIError(
            "Cannot connect to DriftGuard API. "
            "Make sure the FastAPI server is running."
        ) from error

    except httpx.TimeoutException as error:

        raise APIError(
            "The monitoring request timed out."
        ) from error

    except httpx.HTTPStatusError as error:

        try:

            detail = error.response.json().get(
                "detail",
                "Request failed."
            )

        except ValueError:

            detail = "Request failed."

        raise APIError(
            f"API error {error.response.status_code}: "
            f"{detail}"
        ) from error

    except httpx.RequestError as error:

        raise APIError(
            f"Network error: {error}"
        ) from error


def get_health():

    return request_api("GET", "/health")


def get_model():

    return request_api("GET", "/model")


def get_scenarios():

    return request_api("GET", "/scenarios")


def get_summary():

    return request_api("GET", "/summary")


def get_history(limit=100):

    return request_api(
        "GET",
        "/history",
        params={"limit": limit}
    )


def get_run(run_id):

    return request_api(
        "GET",
        f"/history/{run_id}"
    )


def get_alerts(limit=100, severity=None):

    params = {"limit": limit}

    if severity:

        params["severity"] = severity

    return request_api(
        "GET",
        "/alerts",
        params=params
    )


def run_simulation(
    scenario,
    batch_size=500,
    seed=42,
    persist=True
):

    return request_api(
        "POST",
        "/simulate",
        payload={
            "scenario": scenario,
            "batch_size": batch_size,
            "seed": seed,
            "persist": persist
        }
    )


def monitor_dataframe(df, persist=True):

    clean_df = df.replace(
        [float("inf"), float("-inf")],
        float("nan")
    )

    clean_df = clean_df.astype(object).where(
        pd.notna(clean_df),
        None
    )

    return request_api(
        "POST",
        "/monitor",
        payload={
            "records": clean_df.to_dict(
                orient="records"
            ),
            "persist": persist
        }
    )


if __name__ == "__main__":

    print("=" * 65)
    print("DRIFTGUARD AI - DASHBOARD API CLIENT")
    print("=" * 65)

    print("\nAPI Health:")
    print(get_health())

    print("\nModel:")
    print(get_model()["model_name"])

    print("\nDatabase Summary:")
    print(get_summary())

    print("\nDashboard API client verified successfully!")
