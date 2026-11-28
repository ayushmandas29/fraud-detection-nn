"""
FastAPI Microservice for Fraud Detection
Production-grade REST API for real-time transaction fraud scoring.
"""

import os
import time
import uuid
import json
import logging
import secrets
from typing import Optional, List, Dict, Any
from contextlib import asynccontextmanager

import numpy as np
import joblib
from fastapi import FastAPI, HTTPException, Request, Security, status
from fastapi.security.api_key import APIKeyHeader
from fastapi.middleware.cors import CORSMiddleware
from prometheus_client import Counter, Histogram, generate_latest, CONTENT_TYPE_LATEST
from starlette.responses import Response

from src.api.schemas import (
    TransactionRequest,
    PredictionResponse,
    BatchRequest,
    BatchResponse,
    HealthResponse,
    ModelInfoResponse,
    RiskLevel,
)
from src.model.network import focal_loss

logger = logging.getLogger(__name__)

# ── Prometheus Metrics ─────────────────────────────────────
PREDICTION_COUNT = Counter(
    "fraud_predictions_total",
    "Total number of predictions made",
    ["result"],
)
PREDICTION_LATENCY = Histogram(
    "fraud_prediction_latency_seconds",
    "Prediction latency in seconds",
    buckets=[0.005, 0.01, 0.025, 0.05, 0.1, 0.25, 0.5, 1.0],
)
REQUEST_COUNT = Counter(
    "fraud_api_requests_total",
    "Total API requests",
    ["method", "endpoint", "status"],
)

# ── Global State ───────────────────────────────────────────
model = None
scaler = None
model_version = "2.1.0"
training_auc_roc = 0.987
training_auc_pr = 0.850
last_updated = "unknown"
start_time = time.time()
total_predictions = 0
THRESHOLD = 0.5

# ── Configuration ──────────────────────────────────────────
MODEL_PATH = os.environ.get("MODEL_PATH", "models/fraud_detector_v2.1.keras")
SCALER_PATH = os.environ.get("SCALER_PATH", "models/scaler.joblib")
THRESHOLD_PATH = os.environ.get("THRESHOLD_PATH", "reports/threshold.json")
METADATA_PATH = os.environ.get("METADATA_PATH", "models/training_metadata.json")
API_KEY = os.environ.get("API_KEY")  # No default API key in production
ENVIRONMENT = os.environ.get("ENVIRONMENT", "development").lower()
CORS_ORIGINS = os.environ.get("CORS_ORIGINS", "")


def load_threshold():
    """Load optimal decision threshold tuned on validation data."""
    global THRESHOLD
    if os.path.exists(THRESHOLD_PATH):
        try:
            with open(THRESHOLD_PATH, "r") as f:
                data = json.load(f)
                THRESHOLD = float(data.get("threshold", 0.5))
                logger.info(f"Loaded decision threshold from {THRESHOLD_PATH}: {THRESHOLD:.4f}")
        except Exception as e:
            logger.warning(f"Could not load threshold from {THRESHOLD_PATH}: {e}. Defaulting to {THRESHOLD}")
    else:
        logger.info(f"No threshold file found at {THRESHOLD_PATH}. Using default: {THRESHOLD}")


def load_metadata():
    """Load model training metadata from disk."""
    global model_version, training_auc_roc, training_auc_pr, last_updated
    if os.path.exists(METADATA_PATH):
        try:
            with open(METADATA_PATH, "r") as f:
                meta = json.load(f)
                model_version = meta.get("version", model_version)
                results = meta.get("training_results", {})
                training_auc_roc = results.get("best_val_auc_roc", results.get("best_val_auc", training_auc_roc))
                training_auc_pr = results.get("best_val_auc_pr", training_auc_pr)
                last_updated = results.get("timestamp", meta.get("timestamp", last_updated))
                logger.info(f"Loaded training metadata from {METADATA_PATH}: v{model_version}")
        except Exception as e:
            logger.warning(f"Could not load metadata from {METADATA_PATH}: {e}")


def load_model():
    """Load the trained model and scaler from disk."""
    global model, scaler

    try:
        import tensorflow as tf

        if os.path.exists(MODEL_PATH):
            # Load with compile=False for inference (faster and avoids custom loss deserialization)
            model = tf.keras.models.load_model(
                MODEL_PATH,
                custom_objects={
                    "focal_loss_fn": focal_loss(alpha=0.75, gamma=2.0)
                },
                compile=False,
            )
            logger.info(f"Model loaded from {MODEL_PATH} with compile=False")
        else:
            logger.warning(
                f"Model not found at {MODEL_PATH}. "
                f"API will report degraded status."
            )

        if os.path.exists(SCALER_PATH):
            scaler = joblib.load(SCALER_PATH)
            logger.info(f"Scaler loaded from {SCALER_PATH}")
        else:
            logger.warning(f"Scaler not found at {SCALER_PATH}")

    except Exception as e:
        logger.error(f"Error loading model: {e}")


@asynccontextmanager
async def lifespan(app: FastAPI):
    """Application lifespan handler — loads model, threshold, and metadata on startup."""
    load_model()
    load_threshold()
    load_metadata()

    # In production, enforce that API_KEY is set and model is loaded
    if ENVIRONMENT == "production":
        if not API_KEY:
            raise RuntimeError(
                "CRITICAL: API_KEY environment variable is required in production mode. "
                "Set API_KEY in your deployment environment or secrets."
            )
        if model is None:
            raise RuntimeError(
                f"CRITICAL: Production service cannot start without model loaded from {MODEL_PATH}."
            )

    logger.info(f"🚀 Fraud Detection API started in [{ENVIRONMENT}] mode (Threshold={THRESHOLD})")
    yield
    logger.info("🛑 Fraud Detection API shutting down")


# ── FastAPI App ────────────────────────────────────────────
app = FastAPI(
    title="Fraud Detection Neural Network API",
    description=(
        "Real-time transaction fraud detection using deep neural networks. "
        "Processes transactions and returns fraud probability scores "
        "with risk level classifications."
    ),
    version=model_version,
    docs_url="/docs",
    redoc_url="/redoc",
    lifespan=lifespan,
)

# CORS middleware (secure configuration)
if ENVIRONMENT == "production":
    allowed_origins = [o.strip() for o in CORS_ORIGINS.split(",") if o.strip()]
    if not allowed_origins:
        allowed_origins = ["https://banking.example.com"]
    app.add_middleware(
        CORSMiddleware,
        allow_origins=allowed_origins,
        allow_credentials=True,
        allow_methods=["GET", "POST", "OPTIONS"],
        allow_headers=["*"],
    )
else:
    app.add_middleware(
        CORSMiddleware,
        allow_origins=["*"],
        allow_credentials=False,  # Disallow wildcard credentials
        allow_methods=["*"],
        allow_headers=["*"],
    )

# API Key header definition
api_key_header = APIKeyHeader(name="X-API-Key", auto_error=False)


async def verify_api_key(api_key: Optional[str] = Security(api_key_header)) -> str:
    """
    Verify API key with constant-time comparison.
    Development mode allows bypass if no key is set.
    """
    if ENVIRONMENT == "development" and not API_KEY:
        return "dev-key"

    if not api_key:
        raise HTTPException(
            status_code=status.HTTP_403_FORBIDDEN,
            detail="Missing X-API-Key header",
        )

    if not API_KEY or not secrets.compare_digest(api_key, API_KEY):
        raise HTTPException(
            status_code=status.HTTP_403_FORBIDDEN,
            detail="Invalid or unauthorized API key",
        )

    return api_key


def classify_risk(probability: float) -> RiskLevel:
    """Classify fraud probability into risk levels."""
    if probability >= 0.85:
        return RiskLevel.CRITICAL
    elif probability >= 0.60:
        return RiskLevel.HIGH
    elif probability >= 0.30:
        return RiskLevel.MEDIUM
    return RiskLevel.LOW


def _format_features(features: list, amount: float, txn_time: float) -> list:
    """Normalize input features to length 30."""
    feats = list(features)
    if len(feats) == 28:
        feats.extend([amount, txn_time])
    elif len(feats) == 29:
        feats.append(txn_time)
    elif len(feats) != 30:
        raise ValueError(f"Expected 28-30 features, got {len(feats)}")
    return feats


def predict_single(features: list, amount: float, txn_time: float = 0.0) -> tuple:
    """Make a single fraud prediction. Returns (probability, processing_time_ms)."""
    global total_predictions

    start = time.time()
    input_features = _format_features(features, amount, txn_time)
    input_array = np.array([input_features], dtype=np.float32)

    if scaler is not None:
        input_array = scaler.transform(input_array)

    if model is not None:
        probability = float(model.predict(input_array, verbose=0)[0][0])
    else:
        # Fallback pseudo-prediction for development if model is not yet trained
        np.random.seed(hash(tuple(features[:5])) % (2**31))
        probability = float(np.random.beta(0.5, 10))

    processing_time = (time.time() - start) * 1000
    total_predictions += 1

    result = "fraud" if probability >= THRESHOLD else "legitimate"
    PREDICTION_COUNT.labels(result=result).inc()
    PREDICTION_LATENCY.observe(processing_time / 1000)

    return probability, processing_time


# ── API Endpoints ──────────────────────────────────────────

@app.get("/health", response_model=HealthResponse, tags=["System"])
async def health_check():
    """Health check endpoint: reports healthy when model is loaded, degraded otherwise."""
    is_loaded = model is not None
    return HealthResponse(
        status="healthy" if is_loaded else "degraded",
        model_loaded=is_loaded,
        model_version=model_version,
        uptime_seconds=round(time.time() - start_time, 2),
        total_predictions=total_predictions,
    )


@app.get("/model/info", response_model=ModelInfoResponse, tags=["System"])
async def model_info():
    """Get metadata about the loaded model."""
    total_params = model.count_params() if model is not None else 0

    return ModelInfoResponse(
        model_version=model_version,
        architecture="DNN v2 (5-layer BatchNorm + Dropout + Focal Loss)",
        input_features=30,
        total_parameters=total_params,
        training_auc=float(training_auc_roc),
        training_auc_pr=float(training_auc_pr) if training_auc_pr else None,
        threshold=float(THRESHOLD),
        last_updated=str(last_updated),
    )


@app.post(
    "/predict",
    response_model=PredictionResponse,
    dependencies=[Security(verify_api_key)],
    tags=["Predictions"],
)
async def predict_transaction(request: TransactionRequest):
    """
    Predict whether a single transaction is fraudulent.
    Requires X-API-Key authentication header.
    """
    try:
        probability, proc_time = predict_single(
            request.features,
            request.transaction_amount,
            request.transaction_time or 0.0,
        )

        is_fraud = probability >= THRESHOLD
        confidence = abs(probability - 0.5) * 2

        return PredictionResponse(
            transaction_id=f"txn_{uuid.uuid4().hex[:12]}",
            is_fraud=is_fraud,
            fraud_probability=round(probability, 6),
            risk_level=classify_risk(probability),
            confidence=round(confidence, 4),
            processing_time_ms=round(proc_time, 2),
            model_version=model_version,
        )

    except ValueError as ve:
        raise HTTPException(status_code=422, detail=str(ve))
    except Exception as e:
        logger.error(f"Prediction error: {e}")
        raise HTTPException(status_code=500, detail=f"Prediction failed: {str(e)}")


@app.post(
    "/predict/batch",
    response_model=BatchResponse,
    dependencies=[Security(verify_api_key)],
    tags=["Predictions"],
)
async def predict_batch(request: BatchRequest):
    """
    Predict fraud for a batch of transactions using vectorized inference.
    Returns per-item predictions and records per-item errors without failing the batch.
    """
    batch_start = time.time()
    predictions = []
    errors = []
    fraud_count = 0

    valid_indices = []
    input_rows = []

    for idx, txn in enumerate(request.transactions):
        try:
            feats = _format_features(
                txn.features,
                txn.transaction_amount,
                txn.transaction_time or 0.0,
            )
            input_rows.append(feats)
            valid_indices.append(idx)
        except Exception as e:
            errors.append({"index": idx, "error": str(e)})

    if input_rows:
        batch_array = np.array(input_rows, dtype=np.float32)
        if scaler is not None:
            batch_array = scaler.transform(batch_array)

        if model is not None:
            probs = model.predict(batch_array, verbose=0).flatten()
        else:
            probs = np.array([float(np.random.beta(0.5, 10)) for _ in input_rows])

        for prob in probs:
            p = float(prob)
            is_fraud = p >= THRESHOLD
            if is_fraud:
                fraud_count += 1
            confidence = abs(p - 0.5) * 2

            predictions.append(
                PredictionResponse(
                    transaction_id=f"txn_{uuid.uuid4().hex[:12]}",
                    is_fraud=is_fraud,
                    fraud_probability=round(p, 6),
                    risk_level=classify_risk(p),
                    confidence=round(confidence, 4),
                    processing_time_ms=round((time.time() - batch_start) * 1000 / len(input_rows), 2),
                    model_version=model_version,
                )
            )

    total_time = (time.time() - batch_start) * 1000

    return BatchResponse(
        predictions=predictions,
        total_transactions=len(request.transactions),
        fraud_detected=fraud_count,
        total_processing_time_ms=round(total_time, 2),
        errors=errors if errors else None,
    )


@app.get("/metrics", tags=["System"])
async def metrics():
    """Prometheus metrics endpoint."""
    return Response(
        content=generate_latest(),
        media_type=CONTENT_TYPE_LATEST,
    )


@app.middleware("http")
async def log_requests(request: Request, call_next):
    """Log all incoming requests with latency metrics."""
    request_start = time.time()
    response = await call_next(request)
    duration = time.time() - request_start

    REQUEST_COUNT.labels(
        method=request.method,
        endpoint=request.url.path,
        status=response.status_code,
    ).inc()

    logger.info(
        f"{request.method} {request.url.path} "
        f"status={response.status_code} "
        f"duration={duration:.3f}s"
    )

    return response


# ── Run directly ───────────────────────────────────────────
if __name__ == "__main__":
    import uvicorn

    logging.basicConfig(level=logging.INFO)

    uvicorn.run(
        "src.api.app:app",
        host="0.0.0.0",
        port=int(os.environ.get("PORT", 8080)),
        workers=int(os.environ.get("WORKERS", 1)),
        reload=ENVIRONMENT == "development",
    )
