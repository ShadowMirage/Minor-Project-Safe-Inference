# tests/test_monitor.py
from app.config import (
    HEALTH_PENALTY_CONTRACT_FAILURE,
    HEALTH_PENALTY_DRIFT_EVENT,
    HEALTH_PENALTY_LOW_CONFIDENCE,
    HEALTH_CRITICAL_THRESHOLD,
    HEALTH_DEGRADED_THRESHOLD,
)

def compute_score(failures, drifts, low_conf):
    penalty = (
        (failures * HEALTH_PENALTY_CONTRACT_FAILURE) +
        (drifts * HEALTH_PENALTY_DRIFT_EVENT) +
        (low_conf * HEALTH_PENALTY_LOW_CONFIDENCE)
    )
    score = max(0, 100 - penalty)
    if score < HEALTH_CRITICAL_THRESHOLD:
        status = "CRITICAL"
    elif score < HEALTH_DEGRADED_THRESHOLD:
        status = "DEGRADED"
    else:
        status = "HEALTHY"
    return score, status

def test_perfect_health():
    score, status = compute_score(0, 0, 0)
    assert score == 100
    assert status == "HEALTHY"

def test_one_contract_failure():
    score, status = compute_score(1, 0, 0)
    assert score == 95
    assert status == "HEALTHY"

def test_one_drift_event():
    score, status = compute_score(0, 1, 0)
    assert score == 97
    assert status == "HEALTHY"

def test_one_low_confidence():
    score, status = compute_score(0, 0, 1)
    assert score == 98
    assert status == "HEALTHY"

def test_degraded_threshold():
    # Need to drop score below 80
    score, status = compute_score(4, 0, 0)
    assert score == 80
    assert status == "HEALTHY"

    score, status = compute_score(5, 0, 0)
    assert score == 75
    assert status == "DEGRADED"

def test_critical_threshold():
    score, status = compute_score(8, 0, 0)
    assert score == 60
    assert status == "DEGRADED"

    score, status = compute_score(9, 0, 0)
    assert score == 55
    assert status == "CRITICAL"

def test_combined_penalties():
    score, status = compute_score(2, 2, 2)
    expected = 100 - (10 + 6 + 4)
    assert score == expected

def test_score_never_goes_below_zero():
    score, status = compute_score(1000, 1000, 1000)
    assert score == 0
    assert status == "CRITICAL"

def test_penalty_weights_are_correct():
    # Contract failure costs most (5), then drift (3), then low conf (2)
    s1, _ = compute_score(1, 0, 0)
    s2, _ = compute_score(0, 1, 0)
    s3, _ = compute_score(0, 0, 1)
    assert s1 < s2 < s3
