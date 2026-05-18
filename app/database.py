# app/database.py
# SQLite connection manager — creates engine, session factory, initialises tables

import os
from sqlalchemy import create_engine, text
from sqlalchemy.orm import sessionmaker, Session
from app.config import DATABASE_URL, DATABASE_PATH, SCHEMA_PATH


# Ensure database directory exists when DATABASE_PATH includes one.
database_dir = os.path.dirname(DATABASE_PATH)
if database_dir:
    os.makedirs(database_dir, exist_ok=True)

engine = create_engine(
    DATABASE_URL,
    connect_args={"check_same_thread": False},
    echo=False,
)

SessionLocal = sessionmaker(autocommit=False, autoflush=False, bind=engine)


def init_db() -> None:
    """Read schema.sql and execute all CREATE TABLE statements."""
    with open(SCHEMA_PATH, "r") as f:
        sql = f.read()
    with engine.connect() as conn:
        for statement in sql.split(";"):
            stmt = statement.strip()
            if stmt:
                conn.execute(text(stmt))
        conn.commit()


def get_db():
    """FastAPI dependency — yields a database session."""
    db = SessionLocal()
    try:
        yield db
    finally:
        db.close()


# ── Insert helpers ─────────────────────────────────────────────────────────────

def insert_prediction(db: Session, data: dict, commit: bool = True) -> int:
    result = db.execute(
        text("""
            INSERT INTO predictions (
                timestamp, tenure, monthly_charges, total_charges,
                contract, internet_service, payment_method,
                raw_prediction, confidence, confidence_level,
                final_prediction, drift_detected
            ) VALUES (
                :timestamp, :tenure, :monthly_charges, :total_charges,
                :contract, :internet_service, :payment_method,
                :raw_prediction, :confidence, :confidence_level,
                :final_prediction, :drift_detected
            )
        """),
        data,
    )
    if commit:
        db.commit()
    else:
        db.flush()
    return result.lastrowid


def insert_drift_event(db: Session, data: dict, commit: bool = True) -> None:
    db.execute(
        text("""
            INSERT INTO drift_events (timestamp, feature, metric, value, threshold, request_id)
            VALUES (:timestamp, :feature, :metric, :value, :threshold, :request_id)
        """),
        data,
    )
    if commit:
        db.commit()
    else:
        db.flush()


def insert_contract_failure(db: Session, data: dict) -> None:
    db.execute(
        text("""
            INSERT INTO contract_failures (timestamp, field, invalid_value, error_message)
            VALUES (:timestamp, :field, :invalid_value, :error_message)
        """),
        data,
    )
    db.commit()


def insert_health_log(db: Session, data: dict) -> None:
    db.execute(
        text("""
            INSERT INTO health_log (timestamp, health_score, failures, drift_events, low_confidence, status)
            VALUES (:timestamp, :health_score, :failures, :drift_events, :low_confidence, :status)
        """),
        data,
    )
    db.commit()


# ── Query helpers ──────────────────────────────────────────────────────────────

def count_contract_failures(db: Session, window_minutes: int) -> int:
    row = db.execute(
        text("SELECT COUNT(*) FROM contract_failures WHERE timestamp >= strftime('%Y-%m-%dT%H:%M:%SZ', 'now', :w)"),
        {"w": f"-{window_minutes} minutes"},
    ).fetchone()
    return row[0]


def count_drift_events(db: Session, window_minutes: int) -> int:
    row = db.execute(
        text("SELECT COUNT(*) FROM drift_events WHERE timestamp >= strftime('%Y-%m-%dT%H:%M:%SZ', 'now', :w)"),
        {"w": f"-{window_minutes} minutes"},
    ).fetchone()
    return row[0]


def count_low_confidence_predictions(db: Session, window_minutes: int) -> int:
    row = db.execute(
        text("""
            SELECT COUNT(*) FROM predictions
            WHERE confidence_level='LOW' AND timestamp >= strftime('%Y-%m-%dT%H:%M:%SZ', 'now', :w)
        """),
        {"w": f"-{window_minutes} minutes"},
    ).fetchone()
    return row[0]


def count_total_predictions(db: Session, window_minutes: int) -> int:
    row = db.execute(
        text("SELECT COUNT(*) FROM predictions WHERE timestamp >= strftime('%Y-%m-%dT%H:%M:%SZ', 'now', :w)"),
        {"w": f"-{window_minutes} minutes"},
    ).fetchone()
    return row[0]


def get_recent_predictions(db: Session, limit: int = 100) -> list:
    rows = db.execute(
        text("""
            SELECT timestamp, confidence, confidence_level, final_prediction, drift_detected
            FROM predictions ORDER BY id DESC LIMIT :limit
        """),
        {"limit": limit},
    ).fetchall()
    return [dict(r._mapping) for r in rows]


def get_recent_drift_events(db: Session, limit: int = 50) -> list:
    rows = db.execute(
        text("""
            SELECT timestamp, feature, metric, value, threshold
            FROM drift_events ORDER BY id DESC LIMIT :limit
        """),
        {"limit": limit},
    ).fetchall()
    return [dict(r._mapping) for r in rows]


def get_recent_health_log(db: Session, limit: int = 200) -> list:
    rows = db.execute(
        text("""
            SELECT timestamp, health_score, status
            FROM health_log ORDER BY id DESC LIMIT :limit
        """),
        {"limit": limit},
    ).fetchall()
    return [dict(r._mapping) for r in rows]


def get_recent_contract_failures(db: Session, limit: int = 50) -> list:
    rows = db.execute(
        text("""
            SELECT timestamp, field, error_message
            FROM contract_failures ORDER BY id DESC LIMIT :limit
        """),
        {"limit": limit},
    ).fetchall()
    return [dict(r._mapping) for r in rows]


def get_stats(db: Session) -> dict:
    total = db.execute(text("SELECT COUNT(*) FROM predictions")).fetchone()[0]
    low_conf = db.execute(
        text("SELECT COUNT(*) FROM predictions WHERE confidence_level='LOW'")
    ).fetchone()[0]
    drift_count = db.execute(text("SELECT COUNT(*) FROM drift_events")).fetchone()[0]
    failure_count = db.execute(text("SELECT COUNT(*) FROM contract_failures")).fetchone()[0]
    avg_conf_row = db.execute(text("SELECT AVG(confidence) FROM predictions")).fetchone()[0]
    avg_conf = round(avg_conf_row, 4) if avg_conf_row else 0.0
    low_pct = round((low_conf / total * 100), 2) if total > 0 else 0.0
    return {
        "total_predictions": total,
        "low_confidence_pct": low_pct,
        "drift_event_count": drift_count,
        "contract_failure_count": failure_count,
        "avg_confidence": avg_conf,
    }
