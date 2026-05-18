# app/routes/prediction_routes.py
# FastAPI router — /predict, /health, /drift, /stats endpoints

from fastapi import APIRouter, Depends
from sqlalchemy.orm import Session

from app.contracts.prediction_contract import PredictionContract
from app.contracts.response_models import PredictionResponse, HealthResponse, StatsResponse
from app.models.model_loader import get_model
from app.guards.confidence_guard import apply_guard
from app.drift.drift_detector import detect_drift
from app.monitor.health_monitor import calculate_health_score
from app.database import (
    get_db, insert_prediction, insert_drift_event, get_stats,
)
from app.utils.helpers import get_utc_timestamp, feature_dict_to_array
from app.logger import logger

router = APIRouter()


@router.post("/predict", response_model=PredictionResponse)
def predict(payload: PredictionContract, db: Session = Depends(get_db)):
    """
    Main prediction endpoint.
    Pipeline: contract validation → inference → confidence guard → drift detection → DB write → response
    """
    features = payload.model_dump()
    model = get_model()

    # ── Model inference ────────────────────────────────────────────────────────
    X = feature_dict_to_array(features)
    raw_prediction = int(model.predict(X)[0])
    probability = float(model.predict_proba(X)[0].max())

    # ── Confidence guard ───────────────────────────────────────────────────────
    guard_result = apply_guard(raw_prediction, probability)
    final_prediction = guard_result["final_prediction"]
    confidence_level = guard_result["confidence_level"]
    warning = guard_result["warning"]

    if confidence_level == "LOW":
        logger.warning(
            f"[CONFIDENCE GUARD] LOW conf={probability:.3f}"
        )

    # ── Drift detection ────────────────────────────────────────────────────────
    drift_result = detect_drift(features)
    drift_detected = drift_result["drift_detected"]
    drift_details = drift_result["drift_details"]

    # ── Database write ─────────────────────────────────────────────────────────
    timestamp = get_utc_timestamp()
    try:
        prediction_id = insert_prediction(db, {
            "timestamp": timestamp,
            "tenure": features["tenure"],
            "monthly_charges": features["MonthlyCharges"],
            "total_charges": features["TotalCharges"],
            "contract": features["Contract"],
            "internet_service": features["InternetService"],
            "payment_method": features["PaymentMethod"],
            "raw_prediction": raw_prediction,
            "confidence": probability,
            "confidence_level": confidence_level,
            "final_prediction": str(final_prediction),
            "drift_detected": int(drift_detected),
        }, commit=False)

        if drift_detected:
            for detail in drift_details:
                insert_drift_event(db, {
                    "timestamp": timestamp,
                    "feature": detail["feature"],
                    "metric": detail["metric"],
                    "value": detail["value"],
                    "threshold": detail["threshold"],
                    "request_id": prediction_id,
                }, commit=False)
                logger.warning(
                    f"[DRIFT] feature={detail['feature']} metric={detail['metric']} "
                    f"value={detail['value']} threshold={detail['threshold']}"
                )
        db.commit()
    except Exception:
        db.rollback()
        raise

    logger.info(
        f"[PREDICT] request_id={prediction_id} confidence={probability:.3f} "
        f"level={confidence_level} drift={drift_detected}"
    )

    return PredictionResponse(
        prediction=final_prediction,
        confidence=round(probability, 4),
        confidence_level=confidence_level,
        warning=warning,
        drift_detected=drift_detected,
        drift_details=drift_details,
    )


@router.get("/health", response_model=HealthResponse)
def health(db: Session = Depends(get_db)):
    """Return current system health score."""
    result = calculate_health_score()
    return HealthResponse(
        health_score=result["health_score"],
        status=result["status"],
        failures_last_10m=result["failures"],
        drift_events_last_10m=result["drift_events"],
        low_confidence_last_10m=result["low_confidence"],
    )


@router.get("/stats", response_model=StatsResponse)
def stats(db: Session = Depends(get_db)):
    """Return aggregate statistics."""
    data = get_stats(db)
    return StatsResponse(**data)


@router.get("/drift")
def drift_events(db: Session = Depends(get_db)):
    """Return recent drift events."""
    from app.database import get_recent_drift_events
    return {"drift_events": get_recent_drift_events(db)}
