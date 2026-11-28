"""
Integration tests for the FastAPI fraud detection API.
Uses httpx.AsyncClient with ASGITransport for modern async testing.
"""

import httpx
import numpy as np
import pytest
import tensorflow as tf
from sklearn.preprocessing import RobustScaler

import src.api.app as api_module
from src.api.app import app


@pytest.fixture(scope="module")
def tiny_trained_model():
    """Create and compile a minimal 30-feature neural network fixture."""
    model = tf.keras.Sequential(
        [
            tf.keras.layers.Input(shape=(30,)),
            tf.keras.layers.Dense(8, activation="relu"),
            tf.keras.layers.Dense(1, activation="sigmoid"),
        ]
    )
    model.compile(optimizer="adam", loss="binary_crossentropy")
    return model


@pytest.fixture(scope="module")
def fitted_scaler():
    """Create a minimal fitted feature scaler."""
    scaler = RobustScaler()
    X_dummy = np.random.randn(20, 30).astype(np.float32)
    scaler.fit(X_dummy)
    return scaler


try:
    import pytest_asyncio

    async_fixture = pytest_asyncio.fixture
except ImportError:
    async_fixture = pytest.fixture


@async_fixture
async def client(tiny_trained_model, fitted_scaler):
    """Create async test client with active model fixture in development mode."""
    api_module.model = tiny_trained_model
    api_module.scaler = fitted_scaler
    api_module.ENVIRONMENT = "development"
    api_module.API_KEY = None
    transport = httpx.ASGITransport(app=app)
    async with httpx.AsyncClient(transport=transport, base_url="http://test") as ac:
        yield ac


@async_fixture
async def auth_client(tiny_trained_model, fitted_scaler):
    """Create async test client simulating production authentication."""
    api_module.model = tiny_trained_model
    api_module.scaler = fitted_scaler
    api_module.ENVIRONMENT = "production"
    api_module.API_KEY = "prod-secret-key-12345"
    transport = httpx.ASGITransport(app=app)
    async with httpx.AsyncClient(transport=transport, base_url="http://test") as ac:
        yield ac
    # Restore defaults
    api_module.ENVIRONMENT = "development"
    api_module.API_KEY = None


@pytest.fixture
def valid_transaction():
    """A valid transaction request payload."""
    return {
        "features": [
            -1.36,
            -0.07,
            2.54,
            1.38,
            -0.34,
            -0.47,
            -0.18,
            0.09,
            0.36,
            -0.09,
            -0.55,
            -0.62,
            -0.99,
            -0.31,
            1.47,
            -0.47,
            0.21,
            0.03,
            0.40,
            0.25,
            -0.02,
            -0.01,
            -0.06,
            -0.07,
            0.13,
            -0.19,
            0.13,
            -0.02,
        ],
        "transaction_amount": 149.62,
        "transaction_time": 406.0,
    }


class TestHealthEndpoint:
    """Tests for the health check endpoint."""

    @pytest.mark.asyncio
    async def test_health_check_returns_200_healthy_when_model_loaded(self, client):
        """Health endpoint should return healthy when model is present."""
        response = await client.get("/health")
        assert response.status_code == 200
        data = response.json()
        assert data["status"] == "healthy"
        assert data["model_loaded"] is True
        assert "uptime_seconds" in data
        assert "total_predictions" in data

    @pytest.mark.asyncio
    async def test_health_check_reports_degraded_when_no_model(self, client):
        """Health endpoint should report degraded when model is missing."""
        api_module.model = None
        response = await client.get("/health")
        assert response.status_code == 200
        data = response.json()
        assert data["status"] == "degraded"
        assert data["model_loaded"] is False


class TestAuthentication:
    """Tests for API Key enforcement and security."""

    @pytest.mark.asyncio
    async def test_predict_without_key_in_production_returns_403(self, auth_client, valid_transaction):
        """Production environment should reject requests without API key with 403."""
        response = await auth_client.post("/predict", json=valid_transaction)
        assert response.status_code == 403
        assert "Missing X-API-Key" in response.json()["detail"]

    @pytest.mark.asyncio
    async def test_predict_with_wrong_key_returns_403(self, auth_client, valid_transaction):
        """Should reject wrong API keys with 403."""
        response = await auth_client.post(
            "/predict",
            json=valid_transaction,
            headers={"X-API-Key": "incorrect-key"},
        )
        assert response.status_code == 403
        assert "Invalid or unauthorized" in response.json()["detail"]

    @pytest.mark.asyncio
    async def test_predict_with_valid_key_returns_200(self, auth_client, valid_transaction):
        """Should authorize requests with valid API key."""
        response = await auth_client.post(
            "/predict",
            json=valid_transaction,
            headers={"X-API-Key": "prod-secret-key-12345"},
        )
        assert response.status_code == 200
        assert "fraud_probability" in response.json()


class TestPredictEndpoint:
    """Tests for the single prediction endpoint with real model inference."""

    @pytest.mark.asyncio
    async def test_predict_returns_valid_structure(self, client, valid_transaction):
        """Valid prediction request should return complete schema."""
        response = await client.post("/predict", json=valid_transaction)
        assert response.status_code == 200
        data = response.json()
        assert data["transaction_id"].startswith("txn_")
        assert isinstance(data["is_fraud"], bool)
        assert 0.0 <= data["fraud_probability"] <= 1.0
        assert data["risk_level"] in ["LOW", "MEDIUM", "HIGH", "CRITICAL"]
        assert 0.0 <= data["confidence"] <= 1.0
        assert data["processing_time_ms"] >= 0.0

    @pytest.mark.asyncio
    async def test_predict_invalid_features_too_short(self, client):
        """Should reject features with too few values."""
        payload = {
            "features": [0.1, 0.2, 0.3],
            "transaction_amount": 100.0,
        }
        response = await client.post("/predict", json=payload)
        assert response.status_code == 422

    @pytest.mark.asyncio
    async def test_predict_negative_amount(self, client):
        """Should reject negative transaction amount."""
        payload = {
            "features": [0.0] * 28,
            "transaction_amount": -50.0,
        }
        response = await client.post("/predict", json=payload)
        assert response.status_code == 422


class TestBatchPredictEndpoint:
    """Tests for the vectorized batch prediction endpoint."""

    @pytest.mark.asyncio
    async def test_batch_predict_returns_vectorized_results(self, client, valid_transaction):
        """Batch prediction should return correct count and vector results."""
        payload = {"transactions": [valid_transaction, valid_transaction, valid_transaction]}
        response = await client.post("/predict/batch", json=payload)
        assert response.status_code == 200
        data = response.json()
        assert data["total_transactions"] == 3
        assert len(data["predictions"]) == 3
        assert isinstance(data["fraud_detected"], int)

    @pytest.mark.asyncio
    async def test_batch_predict_empty_list_rejected(self, client):
        """Should reject empty transaction lists."""
        response = await client.post("/predict/batch", json={"transactions": []})
        assert response.status_code == 422


class TestMetricsEndpoint:
    """Tests for Prometheus metrics."""

    @pytest.mark.asyncio
    async def test_metrics_endpoint(self, client):
        """Prometheus metrics endpoint should be accessible."""
        response = await client.get("/metrics")
        assert response.status_code == 200
        assert "text/plain" in response.headers.get("content-type", "")
