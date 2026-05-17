# app/guards/confidence_guard.py
# Classifies prediction probability — returns confidence level and warning flag

from app.config import CONFIDENCE_HIGH, CONFIDENCE_MEDIUM


def classify_confidence(probability: float) -> str:
    """Return HIGH, MEDIUM, or LOW based on probability score."""
    if probability >= CONFIDENCE_HIGH:
        return "HIGH"
    elif probability >= CONFIDENCE_MEDIUM:
        return "MEDIUM"
    else:
        return "LOW"


def apply_guard(raw_prediction: int, probability: float) -> dict:
    """
    Apply inference reliability guard.
    Returns dict with final_prediction, confidence_level, and warning.
    LOW confidence → final_prediction becomes 'UNCERTAIN'.
    """
    level = classify_confidence(probability)

    if level == "LOW":
        return {
            "final_prediction": "UNCERTAIN",
            "confidence_level": "LOW",
            "warning": "LOW_CONFIDENCE_FALLBACK_TRIGGERED",
        }
    elif level == "MEDIUM":
        return {
            "final_prediction": raw_prediction,
            "confidence_level": "MEDIUM",
            "warning": None,
        }
    else:
        return {
            "final_prediction": raw_prediction,
            "confidence_level": "HIGH",
            "warning": None,
        }
