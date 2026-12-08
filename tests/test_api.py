from fastapi.testclient import TestClient

from backend.main import app


client = TestClient(app)


def test_health_and_model_status():
    health = client.get("/health")
    status = client.get("/models/status")

    assert health.status_code == 200
    assert health.json()["status"] == "ok"
    assert health.json()["dataset_available"] is True
    assert status.status_code == 200
    assert "ready" in status.json()
    assert status.json()["flattened_features"] == 96


def test_sensor_endpoints():
    latest = client.get("/sensors")
    history = client.get("/sensors/r065c01s01/history?limit=288")

    assert latest.status_code == 200
    assert latest.json()["available"] is True
    assert latest.json()["sensors"][0]["sensor_id"] == "r065c01s01"
    assert latest.json()["sensors"][0]["latest_timestamp"]

    assert history.status_code == 200
    assert history.json()["sensor_id"] == "r065c01s01"
    assert history.json()["interval_minutes"] == 5
    assert len(history.json()["readings"]) <= 288
    assert history.json()["readings"]


def test_metrics_endpoint_and_prediction_history():
    metrics = client.get("/metrics")
    history = client.get("/predictions/history")

    assert metrics.status_code == 200
    assert metrics.json()["available"] is True
    assert set(metrics.json()["metrics"]) >= {"mae", "rmse", "r2", "test_samples"}
    assert metrics.json()["comparison"]

    assert history.status_code == 200
    assert "predictions" in history.json()


def test_unknown_sensor_is_rejected():
    latest = client.get("/sensors/not-a-real-sensor")
    prediction = client.post(
        "/prediction/temperature",
        json={"sensor_id": "not-a-real-sensor"},
    )

    assert latest.status_code == 404
    assert prediction.status_code == 404


def test_frontend_entry_point_is_served():
    response = client.get("/")

    assert response.status_code == 200
    assert "text/html" in response.headers["content-type"]
    assert "COOLAI Dashboard" in response.text
