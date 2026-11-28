
import pytest
from fastapi.testclient import TestClient

from app.main import app


# Sample valid parcel input
VALID_PARCEL = {
    "distance_km": 120.5,
    "weight_kg": 2.5,
    "hub_backlog": 1500,
    "pin_code_tier": 1,
    "declared_value_rs": 2500,
    "transfers": 2,
    "service": "Express",
    "destination": "Indore",
}


@pytest.fixture(scope="module")
def client():
    # Starting the client also triggers FastAPI startup
    with TestClient(app) as test_client:
        yield test_client


def test_home_endpoint(client):
    response = client.get("/")

    assert response.status_code == 200
    assert "API is running" in response.json()["message"]


def test_health_endpoint(client):
    response = client.get("/health")

    assert response.status_code == 200
    assert response.json()["status"] == "healthy"


def test_valid_prediction(client):
    response = client.post("/predict", json=VALID_PARCEL)

    assert response.status_code == 200

    result = response.json()

    assert "predicted_delivery_days" in result
    assert isinstance(result["predicted_delivery_days"], (int, float))
    assert result["predicted_delivery_days"] > 0
    assert result["unit"] == "days"


def test_negative_weight_rejected(client):
    parcel = VALID_PARCEL.copy()
    parcel["weight_kg"] = -2

    response = client.post("/predict", json=parcel)

    assert response.status_code == 422


def test_excessive_hub_backlog_rejected(client):
    parcel = VALID_PARCEL.copy()
    parcel["hub_backlog"] = 9001

    response = client.post("/predict", json=parcel)

    assert response.status_code == 422


def test_missing_feature_rejected(client):
    parcel = VALID_PARCEL.copy()
    del parcel["distance_km"]

    response = client.post("/predict", json=parcel)

    assert response.status_code == 422


def test_extra_feature_rejected(client):
    parcel = VALID_PARCEL.copy()
    parcel["unknown_feature"] = 123

    response = client.post("/predict", json=parcel)

    assert response.status_code == 422
