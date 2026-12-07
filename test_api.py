from fastapi.testclient import TestClient
from app import app

client = TestClient(app)

def test_health_check():
    response = client.get("/health")
    assert response.status_code == 200
    assert response.json() == {"status": "healthy"}

def test_valid_prediction():
    payload = {
        "active_chargers": 12,
        "mean_charging_power": 45.0,
        "queued_vehicles": 4,
        "ambient_temperature": 28.5,
        "transformer_load": 55.0,
        "cooling_efficiency": 75.0,
        "solar_contribution": 50.0,
        "peak_tariff_period": 1
    }
    response = client.post("/predict", json=payload)
    assert response.status_code == 200

def test_invalid_active_chargers():
    payload = {
        "active_chargers": 25,
        "mean_charging_power": 45.0,
        "queued_vehicles": 4,
        "ambient_temperature": 28.5,
        "transformer_load": 55.0,
        "cooling_efficiency": 75.0,
        "solar_contribution": 50.0,
        "peak_tariff_period": 1
    }
    response = client.post("/predict", json=payload)
    assert response.status_code == 422
