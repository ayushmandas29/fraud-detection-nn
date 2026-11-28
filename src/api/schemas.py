"""
Pydantic schemas for the Fraud Detection API.
Defines request/response models with validation.
"""

from typing import List, Optional, Dict, Any
from datetime import datetime, timezone
from enum import Enum

from pydantic import BaseModel, Field, field_validator


class RiskLevel(str, Enum):
    """Risk classification levels."""
    LOW = "LOW"
    MEDIUM = "MEDIUM"
    HIGH = "HIGH"
    CRITICAL = "CRITICAL"


class TransactionRequest(BaseModel):
    """Single transaction prediction request."""
    features: List[float] = Field(
        ...,
        description="PCA-transformed feature vector (V1-V28)",
        min_length=28,
        max_length=30,
    )
    transaction_amount: float = Field(
        ...,
        description="Transaction amount in USD",
        ge=0,
    )
    transaction_time: Optional[float] = Field(
        None,
        description="Seconds elapsed since first transaction in dataset",
    )

    @field_validator("features")
    @classmethod
    def validate_features(cls, v):
        """Ensure features are valid numbers."""
        for i, val in enumerate(v):
            if not isinstance(val, (int, float)):
                raise ValueError(
                    f"Feature at index {i} must be a number, got {type(val)}"
                )
        return v


class PredictionResponse(BaseModel):
    """Single transaction prediction response."""
    transaction_id: str = Field(
        ...,
        description="Unique identifier for this prediction",
    )
    is_fraud: bool = Field(
        ...,
        description="Whether the transaction is predicted as fraudulent",
    )
    fraud_probability: float = Field(
        ...,
        description="Probability of the transaction being fraudulent",
        ge=0.0,
        le=1.0,
    )
    risk_level: RiskLevel = Field(
        ...,
        description="Risk classification level",
    )
    confidence: float = Field(
        ...,
        description="Model confidence in the prediction",
        ge=0.0,
        le=1.0,
    )
    processing_time_ms: float = Field(
        ...,
        description="Time taken to process the request in milliseconds",
    )
    model_version: str = Field(
        ...,
        description="Version of the model used for prediction",
    )
    timestamp: datetime = Field(
        default_factory=lambda: datetime.now(timezone.utc),
        description="Timestamp of the prediction",
    )


class BatchRequest(BaseModel):
    """Batch transaction prediction request."""
    transactions: List[TransactionRequest] = Field(
        ...,
        description="List of transactions to predict",
        min_length=1,
        max_length=100,
    )


class BatchResponse(BaseModel):
    """Batch prediction response."""
    predictions: List[PredictionResponse] = Field(
        ...,
        description="List of predictions for each transaction",
    )
    total_transactions: int = Field(
        ...,
        description="Total number of transactions processed",
    )
    fraud_detected: int = Field(
        ...,
        description="Number of fraudulent transactions detected",
    )
    total_processing_time_ms: float = Field(
        ...,
        description="Total processing time in milliseconds",
    )
    errors: Optional[List[Dict[str, Any]]] = Field(
        default=None,
        description="Per-item error details if any transaction failed in batch",
    )


class HealthResponse(BaseModel):
    """Health check response."""
    status: str = Field(
        ...,
        description="Service health status",
    )
    model_loaded: bool = Field(
        ...,
        description="Whether the model is loaded and ready",
    )
    model_version: str = Field(
        ...,
        description="Loaded model version",
    )
    uptime_seconds: float = Field(
        ...,
        description="Service uptime in seconds",
    )
    total_predictions: int = Field(
        ...,
        description="Total number of predictions served",
    )


class ModelInfoResponse(BaseModel):
    """Model information response."""
    model_version: str
    architecture: str
    input_features: int
    total_parameters: int
    training_auc: float
    training_auc_pr: Optional[float] = None
    threshold: float
    last_updated: str
