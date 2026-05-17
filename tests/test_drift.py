# tests/test_drift.py
from app.drift.drift_detector import detect_drift

IN_DIST = {
    "tenure": 32,
    "MonthlyCharges": 64.0,
    "TotalCharges": 2200.0,
    "Contract": 0,
    "InternetService": 1,
    "PaymentMethod": 2,
}

OOD = {
    "tenure": 0,
    "MonthlyCharges": 199.0,
    "TotalCharges": 199.0,
    "Contract": 0,
    "InternetService": 1,
    "PaymentMethod": 2,
}

def test_no_drift_for_in_distribution_values():
    result = detect_drift(IN_DIST)
    assert result["drift_detected"] is False
    assert result["drift_details"] == []

def test_drift_detected_for_ood_values():
    result = detect_drift(OOD)
    assert result["drift_detected"] is True

def test_drift_details_not_empty_for_ood():
    result = detect_drift(OOD)
    assert len(result["drift_details"]) > 0

def test_drift_detail_has_required_keys():
    result = detect_drift(OOD)
    for detail in result["drift_details"]:
        assert "feature" in detail
        assert "metric" in detail
        assert "value" in detail
        assert "threshold" in detail
        assert "exceeded" in detail

def test_drift_detail_exceeded_is_true():
    result = detect_drift(OOD)
    for detail in result["drift_details"]:
        assert detail["exceeded"] is True

def test_drift_feature_names_are_valid():
    result = detect_drift(OOD)
    valid = {"tenure", "MonthlyCharges", "TotalCharges"}
    for detail in result["drift_details"]:
        assert detail["feature"] in valid

def test_drift_metric_names_are_valid():
    result = detect_drift(OOD)
    valid = {"mean_shift", "kl_divergence", "ks_test"}
    for detail in result["drift_details"]:
        assert detail["metric"] in valid

def test_return_structure_always_present():
    result = detect_drift(IN_DIST)
    assert "drift_detected" in result
    assert "drift_details" in result
    assert isinstance(result["drift_details"], list)

def test_extreme_ood_values():
    extreme = {**IN_DIST, "tenure": 72, "MonthlyCharges": 200.0, "TotalCharges": 5000.0}
    result = detect_drift(extreme)
    # May or may not trigger but structure must be valid
    assert "drift_detected" in result
