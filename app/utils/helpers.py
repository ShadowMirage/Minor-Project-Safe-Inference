# app/utils/helpers.py
# Shared utility functions

import numpy as np
from datetime import datetime, timezone
from app.config import FEATURE_COLUMNS


def get_utc_timestamp() -> str:
    """Return current UTC time as ISO 8601 string."""
    return datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")


def feature_dict_to_array(features: dict) -> np.ndarray:
    """
    Convert a feature dict to a numpy array in the correct column order.
    Column order must match training order defined in FEATURE_COLUMNS.
    """
    return np.array([[features[col] for col in FEATURE_COLUMNS]])


def clean_json_value(value) -> str:
    """Convert any value to a clean JSON-safe string representation."""
    if value is None:
        return "null"
    return str(value)
