"""
Integration Tests for FastAPI REST API Endpoints.
"""

import pytest
from fastapi.testclient import TestClient
from api.main import app


@pytest.fixture
def client():
    return TestClient(app)


def test_health_check_endpoint(client):
    response = client.get("/health")
    assert response.status_code == 200
    data = response.json()
    assert data["status"] == "healthy"


def test_root_endpoint(client):
    response = client.get("/")
    assert response.status_code == 200
    data = response.json()
    assert data["status"] == "operational"
    assert "horizons_supported_hours" in data


def test_cpcb_categories_endpoint(client):
    response = client.get("/api/v1/health/categories")
    assert response.status_code == 200
    categories = response.json()
    assert len(categories) == 6
    names = [c["name"] for c in categories]
    assert "Good" in names
    assert "Severe" in names


def test_health_risk_endpoint(client):
    response = client.get("/api/v1/health/risk?aqi=145.0")
    assert response.status_code == 200
    data = response.json()
    assert data["cpcb_category"] == "Moderate"
    assert "general_population_advice" in data
    assert "sensitive_groups_advice" in data
    assert "medical_disclaimer" in data


def test_forecast_endpoint(client):
    payload = {
        "PM2.5": 65.0,
        "PM10": 120.0,
        "NO2": 45.0,
        "SO2": 20.0,
        "CO": 1.1,
        "O3": 35.0,
        "NH3": 85.0,
        "WS": 2.2,
        "Temperature": 26.0,
        "RH": 60.0,
    }
    response = client.post("/api/v1/forecast", json=payload)
    assert response.status_code == 200
    data = response.json()
    assert "horizons" in data
    assert len(data["horizons"]) == 8
    h_steps = [h["horizon_hours"] for h in data["horizons"]]
    assert h_steps == [1, 3, 6, 12, 24, 48, 72, 168]


def test_anomaly_detect_endpoint(client):
    payload = {
        "measurements": {
            "PM2.5": 280.0,
            "PM10": 100.0, # Anomaly: PM2.5 > PM10
            "NO2": 30.0,
            "SO2": 15.0,
            "CO": 0.8,
            "O3": 25.0,
            "WS": 2.0,
        },
        "recent_pm25_history": [50.0, 52.0, 280.0],
    }
    response = client.post("/api/v1/anomaly/detect", json=payload)
    assert response.status_code == 200
    data = response.json()
    assert "classification" in data
    assert data["classification"] == "likely sensor/data-quality anomaly"


def test_explain_endpoint(client):
    payload = {
        "horizon_hours": 1,
        "measurements": {
            "PM2.5": 65.0,
            "PM10": 120.0,
            "NO2": 45.0,
            "SO2": 20.0,
            "CO": 1.1,
            "O3": 35.0,
            "WS": 2.2,
        }
    }
    response = client.post("/api/v1/explain", json=payload)
    assert response.status_code == 200
    data = response.json()
    assert "predicted_aqi" in data
    assert "top_feature_attributions" in data
    assert len(data["top_feature_attributions"]) > 0
    assert data["method"] == "SHAP TreeExplainer & LIME"

