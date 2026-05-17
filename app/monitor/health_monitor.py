# app/monitor/health_monitor.py
# Background daemon — polls DB every 30s, computes health score, logs alerts

import asyncio
from datetime import datetime, timezone
from app.logger import logger
from app.config import (
    HEALTH_MONITOR_INTERVAL_SECONDS,
    HEALTH_WINDOW_MINUTES,
    HEALTH_PENALTY_CONTRACT_FAILURE,
    HEALTH_PENALTY_DRIFT_EVENT,
    HEALTH_PENALTY_LOW_CONFIDENCE,
    HEALTH_CRITICAL_THRESHOLD,
    HEALTH_DEGRADED_THRESHOLD,
)
from app.database import (
    SessionLocal,
    count_contract_failures,
    count_drift_events,
    count_low_confidence_predictions,
    insert_health_log,
)


def calculate_health_score(window_minutes: int = HEALTH_WINDOW_MINUTES) -> dict:
    """Query last N minutes from DB and compute health score."""
    db = SessionLocal()
    try:
        failures = count_contract_failures(db, window_minutes)
        drift_events = count_drift_events(db, window_minutes)
        low_conf = count_low_confidence_predictions(db, window_minutes)

        penalty = (
            (failures * HEALTH_PENALTY_CONTRACT_FAILURE) +
            (drift_events * HEALTH_PENALTY_DRIFT_EVENT) +
            (low_conf * HEALTH_PENALTY_LOW_CONFIDENCE)
        )
        score = max(0, 100 - penalty)

        if score < HEALTH_CRITICAL_THRESHOLD:
            status = "CRITICAL"
        elif score < HEALTH_DEGRADED_THRESHOLD:
            status = "DEGRADED"
        else:
            status = "HEALTHY"

        return {
            "health_score": score,
            "status": status,
            "failures": failures,
            "drift_events": drift_events,
            "low_confidence": low_conf,
        }
    finally:
        db.close()


def log_health_event(result: dict) -> None:
    """Persist health score to DB."""
    db = SessionLocal()
    try:
        insert_health_log(db, {
            "timestamp": datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ"),
            "health_score": result["health_score"],
            "failures": result["failures"],
            "drift_events": result["drift_events"],
            "low_confidence": result["low_confidence"],
            "status": result["status"],
        })
    finally:
        db.close()


async def run_monitor():
    """Async background daemon loop."""
    logger.info("[HEALTH MONITOR] Started — polling every 30s")
    while True:
        await asyncio.sleep(HEALTH_MONITOR_INTERVAL_SECONDS)
        try:
            result = calculate_health_score()
            log_health_event(result)
            score = result["health_score"]
            status = result["status"]

            if score < HEALTH_CRITICAL_THRESHOLD:
                logger.critical(f"[HEALTH] CRITICAL score={score} status={status}")
            elif score < HEALTH_DEGRADED_THRESHOLD:
                logger.warning(f"[HEALTH] DEGRADED score={score} status={status}")
            else:
                logger.info(f"[HEALTH] score={score} status={status}")
        except Exception as e:
            logger.error(f"[HEALTH MONITOR] Error: {e}")
