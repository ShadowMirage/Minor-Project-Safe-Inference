# tests/test_contracts.py
import pytest
from pydantic import ValidationError
from app.contracts.prediction_contract import PredictionContract

VALID = {
    "tenure": 24,
    "MonthlyCharges": 55.5,
    "TotalCharges": 1200.0,
    "Contract": 0,
    "InternetService": 1,
    "PaymentMethod": 2,
}

def test_valid_input_passes():
    c = PredictionContract(**VALID)
    assert c.tenure == 24

def test_valid_boundary_tenure_zero():
    c = PredictionContract(**{**VALID, "tenure": 0})
    assert c.tenure == 0

def test_valid_boundary_tenure_max():
    c = PredictionContract(**{**VALID, "tenure": 72})
    assert c.tenure == 72

def test_valid_all_contract_types():
    for val in [0, 1, 2]:
        c = PredictionContract(**{**VALID, "Contract": val})
        assert c.Contract == val

def test_valid_all_payment_methods():
    for val in [0, 1, 2, 3]:
        c = PredictionContract(**{**VALID, "PaymentMethod": val})
        assert c.PaymentMethod == val

def test_valid_total_equals_monthly():
    c = PredictionContract(**{**VALID, "MonthlyCharges": 55.5, "TotalCharges": 55.5})
    assert c.TotalCharges == c.MonthlyCharges

def test_tenure_too_high_rejected():
    with pytest.raises(ValidationError) as exc_info:
        PredictionContract(**{**VALID, "tenure": 99})
    errors = exc_info.value.errors()
    assert any("tenure" in str(e["loc"]) for e in errors)

def test_tenure_negative_rejected():
    with pytest.raises(ValidationError):
        PredictionContract(**{**VALID, "tenure": -1})

def test_monthly_charges_zero_rejected():
    with pytest.raises(ValidationError):
        PredictionContract(**{**VALID, "MonthlyCharges": 0.0})

def test_monthly_charges_over_200_rejected():
    with pytest.raises(ValidationError):
        PredictionContract(**{**VALID, "MonthlyCharges": 201.0})

def test_total_charges_zero_rejected():
    with pytest.raises(ValidationError):
        PredictionContract(**{**VALID, "TotalCharges": 0.0})

def test_total_charges_less_than_monthly_rejected():
    with pytest.raises(ValidationError) as exc_info:
        PredictionContract(**{**VALID, "TotalCharges": 10.0, "MonthlyCharges": 55.5})
    errors = exc_info.value.errors()
    assert any("TotalCharges" in str(e["loc"]) for e in errors)

def test_contract_3_rejected():
    with pytest.raises(ValidationError):
        PredictionContract(**{**VALID, "Contract": 3})

def test_internet_service_3_rejected():
    with pytest.raises(ValidationError):
        PredictionContract(**{**VALID, "InternetService": 3})

def test_payment_method_4_rejected():
    with pytest.raises(ValidationError):
        PredictionContract(**{**VALID, "PaymentMethod": 4})

def test_missing_tenure_rejected():
    payload = {k: v for k, v in VALID.items() if k != "tenure"}
    with pytest.raises(ValidationError):
        PredictionContract(**payload)

def test_missing_monthly_charges_rejected():
    payload = {k: v for k, v in VALID.items() if k != "MonthlyCharges"}
    with pytest.raises(ValidationError):
        PredictionContract(**payload)
