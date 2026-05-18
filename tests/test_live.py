#!/usr/bin/env python3
"""
tests/test_live.py
Manual end-to-end test script — run while the API is live at localhost:8000.
Usage: python tests/test_live.py
"""

import sys
import os
import httpx
import pytest

if "pytest" in os.path.basename(sys.argv[0]) and os.environ.get("RUN_LIVE_TESTS") != "1":
    pytest.skip("live API tests require RUN_LIVE_TESTS=1", allow_module_level=True)

BASE = "http://127.0.0.1:8000"
PASS = "\033[92m  PASS\033[0m"
FAIL = "\033[91m  FAIL\033[0m"
HEAD = "\033[94m{}\033[0m"
results = {"passed": 0, "failed": 0}

def check(name, condition, detail=""):
    if condition:
        print(f"{PASS}  {name}")
        results["passed"] += 1
    else:
        print(f"{FAIL}  {name}  <- {detail}")
        results["failed"] += 1

def section(title):
    print(f"\n{HEAD.format('-- ' + title + ' ' + '-' * (55 - len(title)))}")

valid_payload = {
    "tenure": 24, "MonthlyCharges": 55.5, "TotalCharges": 1200.0,
    "Contract": 0, "InternetService": 1, "PaymentMethod": 2,
}

# 1. Root
section("Root endpoint")
try:
    r = httpx.get(f"{BASE}/")
    check("GET / returns 200", r.status_code == 200)
    check("status=running", r.json().get("status") == "running")
except Exception as e:
    print(f"\n\033[91mCannot connect to API at {BASE}\033[0m\nError: {e}")
    print("\nMake sure the API is running:  uvicorn app.main:app --reload\n")
    sys.exit(1)

# 2. Valid prediction
section("Valid prediction")
r = httpx.post(f"{BASE}/predict", json=valid_payload)
data = r.json()
check("POST /predict returns 200", r.status_code == 200)
check("Has prediction", "prediction" in data)
check("Has confidence", "confidence" in data)
check("Has confidence_level", "confidence_level" in data)
check("Has drift_detected", "drift_detected" in data)
check("drift_details is list", isinstance(data.get("drift_details"), list))
check("confidence_level valid", data.get("confidence_level") in ("HIGH", "MEDIUM", "LOW"))
check("confidence 0-1", 0.0 <= data.get("confidence", -1) <= 1.0)
check("prediction valid", data.get("prediction") in (0, 1, "UNCERTAIN"))

# 3. Contract failures
section("Contract validation failures")
r = httpx.post(f"{BASE}/predict", json={**valid_payload, "tenure": 99})
d = r.json()
check("tenure=99 -> 422", r.status_code == 422)
check("INVALID_SCHEMA", d.get("error") == "INVALID_SCHEMA")
check("details present", isinstance(d.get("details"), list))
check("mentions tenure", any(x.get("field") == "tenure" for x in d.get("details", [])))
r = httpx.post(f"{BASE}/predict", json={**valid_payload, "tenure": -5})
check("tenure=-5 -> 422", r.status_code == 422)
r = httpx.post(f"{BASE}/predict", json={**valid_payload, "MonthlyCharges": 0.0})
check("MonthlyCharges=0 -> 422", r.status_code == 422)
r = httpx.post(f"{BASE}/predict", json={**valid_payload, "TotalCharges": 10.0})
check("TotalCharges<Monthly -> 422", r.status_code == 422)
r = httpx.post(f"{BASE}/predict", json={**valid_payload, "Contract": 5})
check("Contract=5 -> 422", r.status_code == 422)
r = httpx.post(f"{BASE}/predict", json={})
check("Empty body -> 422", r.status_code == 422)

# 4. Drift detection
section("Drift detection")
ood = {"tenure": 0, "MonthlyCharges": 199.0, "TotalCharges": 199.0,
       "Contract": 0, "InternetService": 1, "PaymentMethod": 2}
r = httpx.post(f"{BASE}/predict", json=ood)
d = r.json()
check("OOD -> 200", r.status_code == 200)
check("drift_detected=True", d.get("drift_detected") is True)
check("drift_details non-empty", len(d.get("drift_details", [])) > 0)
if d.get("drift_details"):
    det = d["drift_details"][0]
    check("has feature", "feature" in det)
    check("has metric", "metric" in det)
    check("has value", "value" in det)
    check("has threshold", "threshold" in det)

# 5. Health
section("Health endpoint")
r = httpx.get(f"{BASE}/health")
d = r.json()
check("GET /health -> 200", r.status_code == 200)
check("health_score present", "health_score" in d)
check("score 0-100", 0 <= d.get("health_score", -1) <= 100)
check("status valid", d.get("status") in ("HEALTHY", "DEGRADED", "CRITICAL"))

# 6. Stats
section("Stats endpoint")
r = httpx.get(f"{BASE}/stats")
d = r.json()
check("GET /stats -> 200", r.status_code == 200)
check("total_predictions", "total_predictions" in d)
check("avg_confidence", "avg_confidence" in d)
before_total = d.get("total_predictions", 0)
httpx.post(f"{BASE}/predict", json=valid_payload)
d2 = httpx.get(f"{BASE}/stats").json()
check("total increments", d2["total_predictions"] > before_total)

# 7. Drift endpoint
section("Drift events endpoint")
r = httpx.get(f"{BASE}/drift")
d = r.json()
check("GET /drift -> 200", r.status_code == 200)
check("drift_events key", "drift_events" in d)
check("is list", isinstance(d.get("drift_events"), list))

# Summary
total = results["passed"] + results["failed"]
print(f"\n{'=' * 60}")
print(f"  Results: {results['passed']}/{total} passed", end="")
if results["failed"] == 0:
    print("  \033[92mAll tests passed\033[0m")
else:
    print(f"  \033[91m{results['failed']} failed\033[0m")
print(f"{'=' * 60}\n")
sys.exit(0 if results["failed"] == 0 else 1)
