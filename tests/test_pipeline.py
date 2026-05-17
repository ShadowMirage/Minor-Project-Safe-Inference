# tests/test_pipeline.py
# End-to-end integration tests — full request lifecycle via TestClient

import pytest
from fastapi.testclient import TestClient
from app.main import app

client = TestClient(app)

VALID = {
    "tenure": 24,
    "MonthlyCharges": 55.5,
    "TotalCharges": 1200.0,
    "Contract": 0,
    "InternetService": 1,
    "PaymentMethod": 2,
}

def test_root_returns_running():
    r = client.get("/")
    assert r.status_code == 200
    assert r.json()["status"] == "running"

def test_predict_valid_returns_200():
    r = client.post("/predict", json=VALID)
    assert r.status_code == 200

def test_predict_response_has_all_fields():
    r = client.post("/predict", json=VALID)
    data = r.json()
    for key in ["prediction", "confidence", "confidence_level", "warning", "drift_detected", "drift_details"]:
        assert key in data

def test_predict_confidence_level_valid():
    r = client.post("/predict", json=VALID)
    assert r.json()["confidence_level"] in ("HIGH", "MEDIUM", "LOW")

def test_predict_confidence_is_float_between_0_and_1():
    r = client.post("/predict", json=VALID)
    conf = r.json()["confidence"]
    assert 0.0 <= conf <= 1.0

def test_predict_drift_details_is_list():
    r = client.post("/predict", json=VALID)
    assert isinstance(r.json()["drift_details"], list)

def test_predict_prediction_is_int_or_uncertain():
    r = client.post("/predict", json=VALID)
    pred = r.json()["prediction"]
    assert pred in (0, 1, "UNCERTAIN")

def test_predict_no_warning_when_high_confidence():
    r = client.post("/predict", json={**VALID, "tenure": 60, "TotalCharges": 5000.0})
    data = r.json()
    if data["confidence_level"] == "HIGH":
        assert data["warning"] is None

def test_predict_warning_set_when_low_confidence():
    r = client.post("/predict", json=VALID)
    data = r.json()
    if data["confidence_level"] == "LOW":
        assert data["warning"] == "LOW_CONFIDENCE_FALLBACK_TRIGGERED"
        assert data["prediction"] == "UNCERTAIN"

def test_predict_invalid_tenure_returns_422():
    r = client.post("/predict", json={**VALID, "tenure": 99})
    assert r.status_code == 422

def test_predict_422_has_invalid_schema_error():
    r = client.post("/predict", json={**VALID, "tenure": 99})
    assert r.json()["error"] == "INVALID_SCHEMA"

def test_predict_422_details_contains_field():
    r = client.post("/predict", json={**VALID, "tenure": 99})
    details = r.json()["details"]
    assert any(d["field"] == "tenure" for d in details)

def test_predict_total_less_than_monthly_returns_422():
    r = client.post("/predict", json={**VALID, "TotalCharges": 10.0})
    assert r.status_code == 422

def test_predict_missing_field_returns_422():
    payload = {k: v for k, v in VALID.items() if k != "tenure"}
    r = client.post("/predict", json=payload)
    assert r.status_code == 422

def test_predict_monthly_charges_zero_returns_422():
    r = client.post("/predict", json={**VALID, "MonthlyCharges": 0.0})
    assert r.status_code == 422

def test_predict_contract_out_of_range_returns_422():
    r = client.post("/predict", json={**VALID, "Contract": 5})
    assert r.status_code == 422

def test_predict_empty_body_returns_422():
    r = client.post("/predict", json={})
    assert r.status_code == 422

def test_predict_ood_values_trigger_drift():
    ood = {"tenure": 0, "MonthlyCharges": 199.0, "TotalCharges": 199.0,
           "Contract": 0, "InternetService": 1, "PaymentMethod": 2}
    r = client.post("/predict", json=ood)
    assert r.status_code == 200
    data = r.json()
    assert data["drift_detected"] is True
    assert len(data["drift_details"]) > 0

def test_drift_details_structure_on_ood():
    ood = {"tenure": 0, "MonthlyCharges": 199.0, "TotalCharges": 199.0,
           "Contract": 0, "InternetService": 1, "PaymentMethod": 2}
    r = client.post("/predict", json=ood)
    for detail in r.json()["drift_details"]:
        for key in ["feature", "metric", "value", "threshold"]:
            assert key in detail

def test_health_returns_200():
    r = client.get("/health")
    assert r.status_code == 200

def test_health_has_score():
    r = client.get("/health")
    data = r.json()
    assert "health_score" in data
    assert isinstance(data["health_score"], int)

def test_health_score_in_valid_range():
    r = client.get("/health")
    assert 0 <= r.json()["health_score"] <= 100

def test_health_status_is_valid():
    r = client.get("/health")
    assert r.json()["status"] in ("HEALTHY", "DEGRADED", "CRITICAL")

def test_health_has_all_fields():
    r = client.get("/health")
    data = r.json()
    for key in ["failures_last_10m", "drift_events_last_10m", "low_confidence_last_10m"]:
        assert key in data

def test_stats_returns_200():
    r = client.get("/stats")
    assert r.status_code == 200

def test_stats_has_all_fields():
    r = client.get("/stats")
    data = r.json()
    for key in ["total_predictions", "low_confidence_pct", "drift_event_count",
                 "contract_failure_count", "avg_confidence"]:
        assert key in data

def test_stats_total_increases_after_prediction():
    before = client.get("/stats").json()["total_predictions"]
    client.post("/predict", json=VALID)
    after = client.get("/stats").json()["total_predictions"]
    assert after == before + 1

def test_stats_failure_count_increases_after_invalid():
    before = client.get("/stats").json()["contract_failure_count"]
    client.post("/predict", json={**VALID, "tenure": 99})
    after = client.get("/stats").json()["contract_failure_count"]
    assert after == before + 1

def test_drift_endpoint_returns_200():
    r = client.get("/drift")
    assert r.status_code == 200

def test_drift_endpoint_has_drift_events_key():
    assert "drift_events" in client.get("/drift").json()

def test_drift_endpoint_returns_list():
    assert isinstance(client.get("/drift").json()["drift_events"], list)
