# tests/test_guards.py
from app.guards.confidence_guard import classify_confidence, apply_guard

def test_high_confidence():
    assert classify_confidence(0.90) == "HIGH"

def test_medium_confidence():
    assert classify_confidence(0.75) == "MEDIUM"

def test_low_confidence():
    assert classify_confidence(0.50) == "LOW"

def test_boundary_exactly_high():
    assert classify_confidence(0.85) == "HIGH"

def test_boundary_exactly_medium():
    assert classify_confidence(0.65) == "MEDIUM"

def test_boundary_just_below_high():
    assert classify_confidence(0.8499) == "MEDIUM"

def test_boundary_just_below_medium():
    assert classify_confidence(0.6499) == "LOW"

def test_apply_guard_high_returns_raw_prediction():
    result = apply_guard(1, 0.92)
    assert result["final_prediction"] == 1
    assert result["confidence_level"] == "HIGH"
    assert result["warning"] is None

def test_apply_guard_high_no_churn():
    result = apply_guard(0, 0.88)
    assert result["final_prediction"] == 0
    assert result["confidence_level"] == "HIGH"

def test_apply_guard_medium_returns_raw_prediction():
    result = apply_guard(0, 0.75)
    assert result["final_prediction"] == 0
    assert result["confidence_level"] == "MEDIUM"
    assert result["warning"] is None

def test_apply_guard_low_returns_uncertain():
    result = apply_guard(1, 0.52)
    assert result["final_prediction"] == "UNCERTAIN"
    assert result["confidence_level"] == "LOW"
    assert result["warning"] == "LOW_CONFIDENCE_FALLBACK_TRIGGERED"

def test_apply_guard_low_stores_no_raw_in_response():
    result = apply_guard(1, 0.50)
    assert result["final_prediction"] == "UNCERTAIN"

def test_apply_guard_very_low_confidence():
    result = apply_guard(0, 0.01)
    assert result["final_prediction"] == "UNCERTAIN"
    assert result["warning"] == "LOW_CONFIDENCE_FALLBACK_TRIGGERED"
