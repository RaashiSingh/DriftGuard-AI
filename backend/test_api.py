import httpx


BASE_URL = "http://127.0.0.1:8000"


def main():

    print("=" * 65)
    print("DRIFTGUARD AI - API VALIDATION")
    print("=" * 65)

    passed = 0

    with httpx.Client(
        base_url=BASE_URL,
        timeout=120.0
    ) as client:

        response = client.get("/")

        assert response.status_code == 200

        print("[PASS] Root endpoint")

        passed += 1

        response = client.get("/health")

        assert response.status_code == 200
        assert response.json()["status"] == "healthy"

        print("[PASS] Health endpoint")

        passed += 1

        response = client.get("/model")

        assert response.status_code == 200
        assert response.json()["feature_count"] == 19

        print("[PASS] Model information endpoint")

        passed += 1

        response = client.get("/scenarios")

        assert response.status_code == 200
        assert response.json()["total_scenarios"] == 9

        print("[PASS] Scenario listing endpoint")

        passed += 1

        response = client.post(
            "/simulate",
            json={
                "scenario": "mixed",
                "batch_size": 500,
                "seed": 42,
                "persist": True
            }
        )

        assert response.status_code == 200

        report = response.json()

        assert report["overall_status"] == "critical"
        assert report["processing_status"] == "completed"

        run_id = report["run_id"]

        print("[PASS] Mixed drift simulation")

        passed += 1

        response = client.get("/history")

        assert response.status_code == 200
        assert response.json()["count"] > 0

        print("[PASS] Monitoring history endpoint")

        passed += 1

        response = client.get(
            f"/history/{run_id}"
        )

        assert response.status_code == 200
        assert response.json()["run_id"] == run_id

        print("[PASS] Individual monitoring run retrieval")

        passed += 1

        response = client.get(
            "/alerts",
            params={"severity": "critical"}
        )

        assert response.status_code == 200

        alerts = response.json()["alerts"]

        assert len(alerts) > 0

        assert all(
            alert["severity"] == "critical"
            for alert in alerts
        )

        print("[PASS] Critical alert filtering")

        passed += 1

        response = client.get("/summary")

        assert response.status_code == 200
        assert response.json()["total_runs"] > 0

        print("[PASS] Database summary endpoint")

        passed += 1

        response = client.post(
            "/simulate",
            json={
                "scenario": "invalid_scenario",
                "batch_size": 500
            }
        )

        assert response.status_code == 422

        print("[PASS] Invalid scenario validation")

        passed += 1

        response = client.post(
            "/simulate",
            json={
                "scenario": "normal",
                "batch_size": 10
            }
        )

        assert response.status_code == 422

        print("[PASS] Invalid batch size validation")

        passed += 1

        response = client.get(
            "/history/nonexistent-run"
        )

        assert response.status_code == 404

        print("[PASS] Missing run handling")

        passed += 1

        response = client.post(
            "/simulate",
            json={
                "scenario": "corrupted_data",
                "batch_size": 500,
                "persist": False
            }
        )

        assert response.status_code == 200

        assert (
            response.json()["processing_status"]
            == "blocked"
        )

        print("[PASS] Corrupted data protection")

        passed += 1

        from simulation.generator import generate_batch

        batch = generate_batch(
            scenario="normal",
            batch_size=500,
            seed=42
        )

        response = client.post(
            "/monitor",
            json={
                "records": batch.to_dict(
                    orient="records"
                ),
                "persist": False
            }
        )

        assert response.status_code == 200

        assert (
            response.json()["processing_status"]
            == "completed"
        )

        print("[PASS] Custom production batch monitoring")

        passed += 1

        response = client.post(
            "/monitor",
            json={
                "records": [
                    {"tenure": 12}
                    for _ in range(100)
                ],
                "persist": False
            }
        )

        assert response.status_code == 200

        assert (
            response.json()["processing_status"]
            == "blocked"
        )

        print("[PASS] Missing feature protection")

        passed += 1

    print("\n" + "=" * 65)

    print(f"API VALIDATION: {passed}/15 TESTS PASSED")

    print("=" * 65)


if __name__ == "__main__":

    main()
