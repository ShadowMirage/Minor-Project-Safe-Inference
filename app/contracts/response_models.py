# app/contracts/response_models.py
# Pydantic response schemas

from pydantic import BaseModel
from typing import Optional, List, Union


class PredictionResponse(BaseModel):
    prediction: Union[int, str]   # 0, 1, or 'UNCERTAIN'
    confidence: float
    confidence_level: str         # HIGH | MEDIUM | LOW
    warning: Optional[str]        # null or warning message
    drift_detected: bool
    drift_details: List[dict]


class HealthResponse(BaseModel):
    health_score: int
    status: str                   # HEALTHY | DEGRADED | CRITICAL
    failures_last_10m: int
    drift_events_last_10m: int
    low_confidence_last_10m: int


class StatsResponse(BaseModel):
    total_predictions: int
    low_confidence_pct: float
    drift_event_count: int
    contract_failure_count: int
    avg_confidence: float


class ErrorDetail(BaseModel):
    field: str
    message: str
    invalid_value: Union[str, int, float, None]


class ErrorResponse(BaseModel):
    error: str
    details: List[ErrorDetail]
