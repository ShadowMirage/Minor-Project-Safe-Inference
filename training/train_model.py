# training/train_model.py
# Full training pipeline — loads CSV, encodes, trains RF, saves .pkl + baseline JSON

import os
import json
import pandas as pd
import numpy as np
import joblib
from sklearn.ensemble import RandomForestClassifier
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import LabelEncoder
from sklearn.metrics import accuracy_score, classification_report

# ── Paths ──────────────────────────────────────────────────────────────────────
BASE_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
CSV_PATH = os.path.join(BASE_DIR, "training", "WA_Fn-UseC_-Telco-Customer-Churn.csv")
MODEL_SAVE_PATH = os.path.join(BASE_DIR, "app", "models", "classifier.pkl")
BASELINE_SAVE_PATH = os.path.join(BASE_DIR, "app", "drift", "baseline_stats.json")

FEATURE_COLUMNS = [
    "tenure",
    "MonthlyCharges",
    "TotalCharges",
    "Contract",
    "InternetService",
    "PaymentMethod",
]

NUMERIC_FEATURES = ["tenure", "MonthlyCharges", "TotalCharges"]
CATEGORICAL_FEATURES = ["Contract", "InternetService", "PaymentMethod"]


def load_and_preprocess(csv_path: str) -> pd.DataFrame:
    df = pd.read_csv(csv_path)
    print(f"[DATA] Loaded {len(df)} rows")

    # Drop customer ID
    if "customerID" in df.columns:
        df.drop(columns=["customerID"], inplace=True)

    # Fix TotalCharges — coerce errors to NaN, fill with median
    df["TotalCharges"] = pd.to_numeric(df["TotalCharges"], errors="coerce")
    df["TotalCharges"].fillna(df["TotalCharges"].median(), inplace=True)

    # Encode target
    df["Churn"] = df["Churn"].map({"Yes": 1, "No": 0})

    # Encode categorical features
    le = LabelEncoder()
    for col in CATEGORICAL_FEATURES:
        df[col] = le.fit_transform(df[col].astype(str))

    return df


def compute_baseline_stats(df: pd.DataFrame) -> dict:
    """Compute mean, std, min, max for numeric drift-monitored features."""
    stats = {}
    for feature in NUMERIC_FEATURES:
        col = df[feature]
        hist, bin_edges = np.histogram(col, bins=20)
        stats[feature] = {
            "mean": round(float(col.mean()), 4),
            "std": round(float(col.std()), 4),
            "min": round(float(col.min()), 4),
            "max": round(float(col.max()), 4),
            "histogram": hist.tolist(),
            "bin_edges": bin_edges.tolist(),
        }
    return stats


def train():
    print("[TRAIN] Starting training pipeline...")

    df = load_and_preprocess(CSV_PATH)

    X = df[FEATURE_COLUMNS]
    y = df["Churn"]

    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.2, random_state=42
    )
    print(f"[TRAIN] Train size: {len(X_train)} | Test size: {len(X_test)}")

    model = RandomForestClassifier(
        n_estimators=100,
        max_depth=10,
        random_state=42,
        n_jobs=-1,
    )
    model.fit(X_train, y_train)

    y_pred = model.predict(X_test)
    acc = accuracy_score(y_test, y_pred)
    print(f"\n[EVAL] Accuracy: {acc:.4f}")
    print("\n[EVAL] Classification Report:")
    print(classification_report(y_test, y_pred, target_names=["No Churn", "Churn"]))

    # Save model
    os.makedirs(os.path.dirname(MODEL_SAVE_PATH), exist_ok=True)
    joblib.dump(model, MODEL_SAVE_PATH)
    print(f"\n[SAVE] Model saved to {MODEL_SAVE_PATH}")

    # Compute and save baseline stats from training data
    stats = compute_baseline_stats(X_train)
    os.makedirs(os.path.dirname(BASELINE_SAVE_PATH), exist_ok=True)
    with open(BASELINE_SAVE_PATH, "w") as f:
        json.dump(stats, f, indent=2)
    print(f"[SAVE] Baseline stats saved to {BASELINE_SAVE_PATH}")
    print("\n[TRAIN] Pipeline complete.")


if __name__ == "__main__":
    train()
