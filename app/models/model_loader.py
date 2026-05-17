# app/models/model_loader.py
# Loads classifier.pkl — exposes load_model() and get_model() singleton

import joblib
from app.config import MODEL_PATH
from app.logger import logger

_model = None


def load_model():
    """Load the model from disk into memory. Called once at startup."""
    global _model
    logger.info(f"[MODEL] Loading model from {MODEL_PATH}")
    _model = joblib.load(MODEL_PATH)
    logger.info("[MODEL] Model loaded successfully")


def get_model():
    """Return the loaded model singleton. Raises if not loaded."""
    if _model is None:
        raise FileNotFoundError("Model not loaded. Call load_model() at startup.")
    return _model
