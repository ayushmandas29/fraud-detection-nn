"""
Integration tests for the FastAPI fraud detection API.
"""

import pytest
from fastapi.testclient import TestClient

from src.api.app import app


@pytest.fixture
def client():
    """Create a test client."""
    return TestClient(app)


@pytest.fixture
def valid_transaction():
    """A valid transaction request payload."""
    return {
        "features": [
            -1.36, -0.07, 2.54, 1.38, -0.34, -0.47, -0.18, 0.09,
            0.36, -0.09, -0.55, -0.62, -0.99, -0.31, 1.47, -0.47,
            0.21, 0.03, 0.40, 0.25, -0.02, -0.01, -0.06, -0.07,
            0.13, -0.19, 0.13, -0.02
        ],
        "transaction_amount": 149.62,
        "transaction_time": 406.0,
    }


class TestHealthEndpoint:
    """Tests for the health check endpoint."""

    def test_health_check_returns_200(self, client):
        """Health endpoint should return 200."""
        response = client.get("/health")
        assert response.status_code == 200

    def test_health_check_response_format(self, client):
        """Health response should have required fields."""
        response = client.get("/health")
        data = response.json()
        assert "status" in data
        assert "model_loaded" in data
        assert "model_version" in data
        assert "uptime_seconds" in data
        assert "total_predictions" in data

    def test_health_check_status_healthy(self, client):
        """Status should be 'healthy'."""
        response = client.get("/health")
        assert response.json()["status"] == "healthy"


class TestModelInfoEndpoint:
    """Tests for the model info endpoint."""

    def test_model_info_returns_200(self, client):
        """Model info endpoint should return 200."""
        response = client.get("/model/info")
        assert response.status_code == 200

    def test_model_info_has_version(self, client):
        """Response should include model version."""
        response = client.get("/model/info")
        data = response.json()
        assert "model_version" in data
        assert "architecture" in data
        assert "input_features" in data


class TestPredictEndpoint:
    """Tests for the single prediction endpoint."""

    def test_predict_returns_200(self, client, valid_transaction):
        """Valid prediction request should return 200."""
        response = client.post("/predict", json=valid_transaction)
        assert response.status_code == 200

    def test_predict_response_format(self, client, valid_transaction):
        """Prediction response should have all required fields."""
        response = client.post("/predict", json=valid_transaction)
        data = response.json()
        assert "transaction_id" in data
        assert "is_fraud" in data
        assert "fraud_probability" in data
        assert "risk_level" in data
        assert "confidence" in data
        assert "processing_time_ms" in data
        assert "model_version" in data

    def test_predict_probability_range(self, client, valid_transaction):
        """Fraud probability should be between 0 and 1."""
        response = client.post("/predict", json=valid_transaction)
        prob = response.json()["fraud_probability"]
        assert 0.0 <= prob <= 1.0

    def test_predict_valid_risk_levels(self, client, valid_transaction):
        """Risk level should be a valid enum value."""
        response = client.post("/predict", json=valid_transaction)
        risk = response.json()["risk_level"]
        assert risk in ["LOW", "MEDIUM", "HIGH", "CRITICAL"]

    def test_predict_transaction_id_format(self, client, valid_transaction):
        """Transaction ID should start with 'txn_'."""
        response = client.post("/predict", json=valid_transaction)
        txn_id = response.json()["transaction_id"]
        assert txn_id.startswith("txn_")

    def test_predict_invalid_features_too_short(self, client):
        """Should reject features with too few values."""
        payload = {
            "features": [0.1, 0.2, 0.3],
            "transaction_amount": 100.0,
        }
        response = client.post("/predict", json=payload)
        assert response.status_code == 422

    def test_predict_missing_amount(self, client):
        """Should reject request without transaction_amount."""
        payload = {
            "features": [0.0] * 28,
        }
        response = client.post("/predict", json=payload)
        assert response.status_code == 422

    def test_predict_negative_amount(self, client):
        """Should reject negative transaction amount."""
        payload = {
            "features": [0.0] * 28,
            "transaction_amount": -100.0,
        }
        response = client.post("/predict", json=payload)
        assert response.status_code == 422


class TestBatchPredictEndpoint:
    """Tests for the batch prediction endpoint."""

    def test_batch_predict_returns_200(self, client, valid_transaction):
        """Batch prediction should return 200."""
        payload = {"transactions": [valid_transaction, valid_transaction]}
        response = client.post("/predict/batch", json=payload)
        assert response.status_code == 200

    def test_batch_predict_response_format(self, client, valid_transaction):
        """Batch response should have correct structure."""
        payload = {"transactions": [valid_transaction]}
        response = client.post("/predict/batch", json=payload)
        data = response.json()
        assert "predictions" in data
        assert "total_transactions" in data
        assert "fraud_detected" in data
        assert "total_processing_time_ms" in data

    def test_batch_predict_correct_count(self, client, valid_transaction):
        """Should return correct number of predictions."""
        n = 5
        payload = {"transactions": [valid_transaction] * n}
        response = client.post("/predict/batch", json=payload)
        data = response.json()
        assert data["total_transactions"] == n
        assert len(data["predictions"]) == n

    def test_batch_predict_empty_list(self, client):
        """Should reject empty transaction list."""
        payload = {"transactions": []}
        response = client.post("/predict/batch", json=payload)
        assert response.status_code == 422


class TestMetricsEndpoint:
    """Tests for the Prometheus metrics endpoint."""

    def test_metrics_returns_200(self, client):
        """Metrics endpoint should return 200."""
        response = client.get("/metrics")
        assert response.status_code == 200

    def test_metrics_content_type(self, client):
        """Metrics should have correct content type."""
        response = client.get("/metrics")
        assert "text/plain" in response.headers.get("content-type", "")


class TestAPIDocumentation:
    """Tests for API documentation endpoints."""

    def test_docs_endpoint(self, client):
        """Swagger docs should be accessible."""
        response = client.get("/docs")
        assert response.status_code == 200

    def test_openapi_schema(self, client):
        """OpenAPI schema should be accessible."""
        response = client.get("/openapi.json")
        assert response.status_code == 200
        data = response.json()
        assert "paths" in data
        assert "/predict" in data["paths"]
