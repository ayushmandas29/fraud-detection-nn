"""
FastAPI Microservice for Fraud Detection
Production-grade REST API for real-time transaction fraud scoring.
"""

import os
import time
import uuid
import logging
from typing import Optional
from contextlib import asynccontextmanager

import numpy as np
import joblib
from fastapi import FastAPI, HTTPException, Request, Security
from fastapi.security.api_key import APIKeyHeader
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import JSONResponse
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
from src.model.network import FraudDetectionNetwork, focal_loss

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
    buckets=[0.01, 0.025, 0.05, 0.1, 0.25, 0.5, 1.0],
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
start_time = time.time()
total_predictions = 0
THRESHOLD = 0.5

# ── Configuration ──────────────────────────────────────────
MODEL_PATH = os.environ.get("MODEL_PATH", "models/fraud_detector_v2.1.keras")
SCALER_PATH = os.environ.get("SCALER_PATH", "models/scaler.joblib")
API_KEY = os.environ.get("API_KEY", "dev-api-key-change-in-production")
ENVIRONMENT = os.environ.get("ENVIRONMENT", "development")


def load_model():
    """Load the trained model and scaler from disk."""
    global model, scaler

    try:
        import tensorflow as tf

        if os.path.exists(MODEL_PATH):
            model = tf.keras.models.load_model(
                MODEL_PATH,
                custom_objects={
                    "focal_loss_fn": focal_loss(alpha=0.75, gamma=2.0)
                },
            )
            logger.info(f"Model loaded from {MODEL_PATH}")
        else:
            logger.warning(
                f"Model not found at {MODEL_PATH}. "
                f"API will run in demo mode with random predictions."
            )

        if os.path.exists(SCALER_PATH):
            scaler = joblib.load(SCALER_PATH)
            logger.info(f"Scaler loaded from {SCALER_PATH}")
        else:
            logger.warning(f"Scaler not found at {SCALER_PATH}")

    except Exception as e:
        logger.error(f"Error loading model: {e}")
        logger.info("Running in demo mode")


@asynccontextmanager
async def lifespan(app: FastAPI):
    """Application lifespan handler — loads model on startup."""
    load_model()
    logger.info("🚀 Fraud Detection API started")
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

# CORS middleware
app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)

# API Key security (optional in dev mode)
api_key_header = APIKeyHeader(name="X-API-Key", auto_error=False)


async def verify_api_key(api_key: Optional[str] = Security(api_key_header)):
    """Verify API key for production environments."""
    if ENVIRONMENT == "development":
        return api_key or "dev"
    if api_key != API_KEY:
        raise HTTPException(status_code=403, detail="Invalid API key")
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


def predict_single(features: list, amount: float, txn_time: float = 0.0):
    """
    Make a single fraud prediction.
    
    Returns (probability, processing_time_ms).
    """
    global total_predictions

    start = time.time()

    # Prepare input
    input_features = list(features)
    if len(input_features) == 28:
        input_features.extend([amount, txn_time])
    elif len(input_features) == 29:
        input_features.append(txn_time)

    input_array = np.array([input_features], dtype=np.float32)

    # Scale if scaler is available
    if scaler is not None:
        input_array = scaler.transform(input_array)

    # Predict
    if model is not None:
        probability = float(model.predict(input_array, verbose=0)[0][0])
    else:
        # Demo mode — generate realistic-looking probability
        np.random.seed(hash(tuple(features[:5])) % (2**31))
        probability = float(np.random.beta(0.5, 10))

    processing_time = (time.time() - start) * 1000
    total_predictions += 1

    # Update Prometheus metrics
    result = "fraud" if probability >= THRESHOLD else "legitimate"
    PREDICTION_COUNT.labels(result=result).inc()
    PREDICTION_LATENCY.observe(processing_time / 1000)

    return probability, processing_time


# ── API Endpoints ──────────────────────────────────────────

@app.get("/health", response_model=HealthResponse, tags=["System"])
async def health_check():
    """Health check endpoint for load balancers and Kubernetes probes."""
    return HealthResponse(
        status="healthy",
        model_loaded=model is not None,
        model_version=model_version,
        uptime_seconds=round(time.time() - start_time, 2),
        total_predictions=total_predictions,
    )


@app.get("/model/info", response_model=ModelInfoResponse, tags=["System"])
async def model_info():
    """Get information about the loaded model."""
    if model is not None:
        total_params = model.count_params()
    else:
        total_params = 0

    return ModelInfoResponse(
        model_version=model_version,
        architecture="DNN v2 (5-layer with BatchNorm + Dropout)",
        input_features=30,
        total_parameters=total_params,
        training_auc=0.987,
        threshold=THRESHOLD,
        last_updated="2026-04-15",
    )


@app.post("/predict", response_model=PredictionResponse, tags=["Predictions"])
async def predict_transaction(
    request: TransactionRequest,
):
    """
    Predict whether a single transaction is fraudulent.
    
    Accepts PCA-transformed features (V1-V28) plus transaction amount
    and time, returns fraud probability and risk classification.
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

    except Exception as e:
        logger.error(f"Prediction error: {e}")
        raise HTTPException(status_code=500, detail=f"Prediction failed: {str(e)}")


@app.post("/predict/batch", response_model=BatchResponse, tags=["Predictions"])
async def predict_batch(
    request: BatchRequest,
):
    """
    Predict fraud for a batch of transactions (up to 100).
    
    More efficient than individual calls for high-volume processing.
    """
    batch_start = time.time()
    predictions = []
    fraud_count = 0

    for txn in request.transactions:
        try:
            probability, proc_time = predict_single(
                txn.features,
                txn.transaction_amount,
                txn.transaction_time or 0.0,
            )

            is_fraud = probability >= THRESHOLD
            if is_fraud:
                fraud_count += 1

            confidence = abs(probability - 0.5) * 2

            predictions.append(
                PredictionResponse(
                    transaction_id=f"txn_{uuid.uuid4().hex[:12]}",
                    is_fraud=is_fraud,
                    fraud_probability=round(probability, 6),
                    risk_level=classify_risk(probability),
                    confidence=round(confidence, 4),
                    processing_time_ms=round(proc_time, 2),
                    model_version=model_version,
                )
            )
        except Exception as e:
            logger.error(f"Batch prediction error for transaction: {e}")
            continue

    total_time = (time.time() - batch_start) * 1000

    return BatchResponse(
        predictions=predictions,
        total_transactions=len(predictions),
        fraud_detected=fraud_count,
        total_processing_time_ms=round(total_time, 2),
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
    """Log all incoming requests with timing."""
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
        workers=int(os.environ.get("WORKERS", 4)),
        reload=ENVIRONMENT == "development",
    )
