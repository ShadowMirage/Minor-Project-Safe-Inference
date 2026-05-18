# app/config.py
# Global constants — thresholds, paths, DB URL, log rotation settings

import os

# ── Paths ──────────────────────────────────────────────────────────────────────
BASE_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))

MODEL_PATH = os.path.join(BASE_DIR, "app", "models", "classifier.pkl")
BASELINE_STATS_PATH = os.path.join(BASE_DIR, "app", "drift", "baseline_stats.json")
LOG_PATH = os.path.join(BASE_DIR, "logs", "runtime.log")
DATABASE_PATH = os.environ.get(
    "SAFEINFERENCE_DATABASE_PATH",
    os.path.join(BASE_DIR, "database", "runtime.db"),
)
DATABASE_URL = f"sqlite:///{DATABASE_PATH}"
SCHEMA_PATH = os.path.join(BASE_DIR, "app", "db", "schema.sql")

# ── Feature columns (must match training order) ────────────────────────────────
FEATURE_COLUMNS = [
    "tenure",
    "MonthlyCharges",
    "TotalCharges",
    "Contract",
    "InternetService",
    "PaymentMethod",
]

NUMERIC_FEATURES = ["tenure", "MonthlyCharges", "TotalCharges"]

CATEGORICAL_ENCODINGS = {
    "Contract": {
        "Month-to-month": 0,
        "One year": 1,
        "Two year": 2,
    },
    "InternetService": {
        "DSL": 0,
        "Fiber optic": 1,
        "No": 2,
    },
    "PaymentMethod": {
        "Bank transfer (automatic)": 0,
        "Credit card (automatic)": 1,
        "Electronic check": 2,
        "Mailed check": 3,
    },
}

CATEGORICAL_FEATURES = list(CATEGORICAL_ENCODINGS.keys())

# ── Drift detection ────────────────────────────────────────────────────────────
DRIFT_MONITORED_FEATURES = ["tenure", "MonthlyCharges", "TotalCharges"]

DRIFT_THRESHOLDS = {
    "mean_shift": 0.20,   # fraction of std
    "kl_divergence": 0.10,
    "ks_test": 0.05,      # p-value threshold
}

# ── Confidence guard thresholds ────────────────────────────────────────────────
CONFIDENCE_HIGH = 0.85
CONFIDENCE_MEDIUM = 0.65
# below CONFIDENCE_MEDIUM → LOW

# ── Health monitor ─────────────────────────────────────────────────────────────
HEALTH_MONITOR_INTERVAL_SECONDS = 30
HEALTH_WINDOW_MINUTES = 10

HEALTH_PENALTY_CONTRACT_FAILURE = 5
HEALTH_PENALTY_DRIFT_EVENT = 3
HEALTH_PENALTY_LOW_CONFIDENCE = 2

HEALTH_CRITICAL_THRESHOLD = 60
HEALTH_DEGRADED_THRESHOLD = 80

# ── Logging ────────────────────────────────────────────────────────────────────
LOG_ROTATION = "5 MB"
LOG_RETENTION = "10 days"
LOG_COMPRESSION = "zip"
LOG_LEVEL = "DEBUG"

# ── Dashboard ──────────────────────────────────────────────────────────────────
DASHBOARD_REFRESH_INTERVAL = 10  # seconds
API_BASE_URL = "http://127.0.0.1:8000"
