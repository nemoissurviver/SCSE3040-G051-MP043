
from fastapi.testclient import TestClient
from app.main import app

client = TestClient(app)


def test_health():
    response = client.get("/health")

    assert response.status_code == 200
    assert response.json() == {"status": "ok"}


def test_predict_valid_input():
    data = {
        "distance_km": 250,
        "weight_kg": 2.5,
        "hub_backlog": 20,
        "pin_code_tier": 2,
        "declared_value_rs": 1500,
        "transfers": 1,
        "service": "standard",
        "destination": "Metro"
    }

    response = client.post("/predict", json=data)

    assert response.status_code == 200
    assert "predicted_delivery_days" in response.json()


def test_negative_weight_rejected():
    data = {
        "distance_km": 250,
        "weight_kg": -2,
        "hub_backlog": 20,
        "pin_code_tier": 2,
        "declared_value_rs": 1500,
        "transfers": 1,
        "service": "standard",
        "destination": "Metro"
    }

    response = client.post("/predict", json=data)

    assert response.status_code == 422


def test_high_backlog_rejected():
    data = {
        "distance_km": 250,
        "weight_kg": 2.5,
        "hub_backlog": 9001,
        "pin_code_tier": 2,
        "declared_value_rs": 1500,
        "transfers": 1,
        "service": "standard",
        "destination": "Metro"
    }

    response = client.post("/predict", json=data)

    assert response.status_code == 422
