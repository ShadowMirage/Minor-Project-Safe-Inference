# app/utils/helpers.py
# Shared utility functions

import pandas as pd
from datetime import datetime, timezone
from app.config import FEATURE_COLUMNS


def get_utc_timestamp() -> str:
    """Return current UTC time as ISO 8601 string."""
    return datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")


def feature_dict_to_array(features: dict) -> pd.DataFrame:
    """
    Convert a feature dict to a one-row DataFrame in the correct column order.
    Column order must match training order defined in FEATURE_COLUMNS.
    """
    return pd.DataFrame([[features[col] for col in FEATURE_COLUMNS]], columns=FEATURE_COLUMNS)


def clean_json_value(value) -> str:
    """Convert any value to a clean JSON-safe string representation."""
    if value is None:
        return "null"
    return str(value)
