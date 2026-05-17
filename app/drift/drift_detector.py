# app/drift/drift_detector.py
# Compares runtime feature values vs baseline — uses KS test + mean shift + KL divergence

import json
import numpy as np
from scipy import stats
from app.config import BASELINE_STATS_PATH, DRIFT_MONITORED_FEATURES, DRIFT_THRESHOLDS

# Cached in memory
_BASELINE = None


def _load_baseline() -> dict:
    """Lazy load baseline stats on first use to prevent import-time crash."""
    global _BASELINE
    if _BASELINE is None:
        try:
            with open(BASELINE_STATS_PATH, "r") as f:
                _BASELINE = json.load(f)
        except FileNotFoundError:
            raise FileNotFoundError(
                f"Baseline stats file not found at {BASELINE_STATS_PATH}. Run training/train_model.py first."
            )
    return _BASELINE


def _mean_shift(value: float, feature: str) -> dict:
    """Check if value deviates more than threshold * std from baseline mean."""
    baseline = _load_baseline()[feature]
    mean = baseline["mean"]
    std = baseline["std"]
    threshold = DRIFT_THRESHOLDS["mean_shift"] * std
    shift = abs(value - mean)
    exceeded = bool(shift > threshold)
    return {
        "feature": feature,
        "metric": "mean_shift",
        "value": round(shift, 6),
        "threshold": round(threshold, 6),
        "exceeded": exceeded,
    }


def _kl_divergence(value: float, feature: str) -> dict:
    """
    Approximate KL divergence for a single value against baseline distribution.
    Uses a Gaussian approximation of the baseline.
    """
    baseline = _load_baseline()[feature]
    mean = baseline["mean"]
    std = baseline["std"] if baseline["std"] > 0 else 1e-6
    threshold = DRIFT_THRESHOLDS["kl_divergence"]

    # P = baseline distribution (Gaussian), Q = point mass approximated as narrow Gaussian
    p = stats.norm(loc=mean, scale=std)
    q = stats.norm(loc=value, scale=std)

    # Sample points for numerical KL approximation
    x = np.linspace(mean - 4 * std, mean + 4 * std, 200)
    p_vals = p.pdf(x) + 1e-10
    q_vals = q.pdf(x) + 1e-10
    kl = float(np.sum(p_vals * np.log(p_vals / q_vals)) * (x[1] - x[0]))
    kl = abs(kl)
    exceeded = bool(kl > threshold)

    return {
        "feature": feature,
        "metric": "kl_divergence",
        "value": round(kl, 6),
        "threshold": threshold,
        "exceeded": exceeded,
    }


def _ks_test(value: float, feature: str) -> dict:
    """
    Run KS test comparing single incoming value against baseline distribution samples.
    """
    baseline = _load_baseline()[feature]
    mean = baseline["mean"]
    std = baseline["std"] if baseline["std"] > 0 else 1e-6
    threshold = DRIFT_THRESHOLDS["ks_test"]

    # Generate reference sample from baseline distribution
    rng = np.random.default_rng(42)
    reference = rng.normal(loc=mean, scale=std, size=500)
    incoming = rng.normal(loc=value, scale=std, size=30)

    ks_stat, p_value = stats.ks_2samp(reference, incoming)
    exceeded = bool(p_value < threshold)

    return {
        "feature": feature,
        "metric": "ks_test",
        "value": round(float(p_value), 6),
        "threshold": threshold,
        "exceeded": exceeded,
    }


def detect_drift(features: dict) -> dict:
    """
    Run all three drift tests on monitored features.
    Returns drift_detected bool and drift_details list.
    """
    drift_details = []

    for feature in DRIFT_MONITORED_FEATURES:
        if feature not in features:
            continue
        value = float(features[feature])

        for test_fn in [_mean_shift, _kl_divergence, _ks_test]:
            result = test_fn(value, feature)
            if result["exceeded"]:
                drift_details.append(result)

    return {
        "drift_detected": len(drift_details) > 0,
        "drift_details": drift_details,
    }
