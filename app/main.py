# app/main.py
# FastAPI application entry point — registers routes, middleware, startup events

import asyncio
import time
from contextlib import asynccontextmanager

from fastapi import FastAPI, Request, Response
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import JSONResponse
from fastapi.exceptions import RequestValidationError
from fastapi.encoders import jsonable_encoder

from app.logger import logger
from app.database import init_db, SessionLocal, insert_contract_failure
from app.models.model_loader import load_model
from app.monitor.health_monitor import run_monitor
from app.routes.prediction_routes import router
from app.utils.helpers import clean_json_value, get_utc_timestamp


# ── Lifespan ───────────────────────────────────────────────────────────────────
@asynccontextmanager
async def lifespan(app: FastAPI):
    """Startup and shutdown logic."""
    logger.info("[STARTUP] Initialising database...")
    init_db()

    logger.info("[STARTUP] Loading ML model...")
    load_model()

    logger.info("[STARTUP] Starting health monitor daemon...")
    monitor_task = asyncio.create_task(run_monitor())

    logger.info("[STARTUP] SafeInference API ready.")
    yield

    monitor_task.cancel()
    logger.info("[SHUTDOWN] SafeInference API shutting down.")


# ── App instance ───────────────────────────────────────────────────────────────
app = FastAPI(
    title="SafeInference Collective",
    description="Contract-Based Runtime Verification Framework for ML Inference",
    version="1.0.0",
    lifespan=lifespan,
)


# ── CORS middleware ────────────────────────────────────────────────────────────
app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)


# ── Request logging middleware ─────────────────────────────────────────────────
@app.middleware("http")
async def log_requests(request: Request, call_next):
    start = time.time()
    response: Response = await call_next(request)
    duration_ms = round((time.time() - start) * 1000, 2)
    logger.info(
        f"[REQUEST] {request.method} {request.url.path} "
        f"status={response.status_code} duration={duration_ms}ms"
    )
    return response


# ── Exception handlers ─────────────────────────────────────────────────────────
@app.exception_handler(RequestValidationError)
async def validation_exception_handler(request: Request, exc: RequestValidationError):
    """Handle Pydantic validation errors — log, store, return 422."""
    errors = exc.errors()
    details = []
    timestamp = get_utc_timestamp()

    db = SessionLocal()
    try:
        for error in errors:
            field = error["loc"][-1] if error["loc"] else "unknown"
            message = error["msg"]
            invalid_value = clean_json_value(error.get("input", "unknown"))

            details.append({
                "field": str(field),
                "message": message,
                "invalid_value": invalid_value,
            })

            logger.warning(f"[CONTRACT FAIL] field={field} value={invalid_value}")

            insert_contract_failure(db, {
                "timestamp": timestamp,
                "field": str(field),
                "invalid_value": invalid_value,
                "error_message": message,
            })
    finally:
        db.close()

    return JSONResponse(
        status_code=422,
        content=jsonable_encoder({"error": "INVALID_SCHEMA", "details": details}),
    )


@app.exception_handler(FileNotFoundError)
async def model_not_found_handler(request: Request, exc: FileNotFoundError):
    logger.error(f"[MODEL] Not available: {exc}")
    return JSONResponse(
        status_code=503,
        content={"error": "MODEL_NOT_AVAILABLE", "detail": str(exc)},
    )


@app.exception_handler(Exception)
async def generic_exception_handler(request: Request, exc: Exception):
    logger.error(f"[ERROR] Unhandled exception: {exc}")
    return JSONResponse(
        status_code=500,
        content={"error": "INTERNAL_ERROR", "detail": "An unexpected error occurred."},
    )


# ── Routes ─────────────────────────────────────────────────────────────────────
app.include_router(router)


@app.get("/")
def root():
    return {"service": "SafeInference Collective", "status": "running"}
