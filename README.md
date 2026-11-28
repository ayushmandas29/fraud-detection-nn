# 🛡️ High-Stakes Fraud Detection Neural Network

[![CI/CD Pipeline](https://github.com/ayushmandas29/fraud-detection-nn/actions/workflows/ci-cd.yml/badge.svg)](https://github.com/ayushmandas29/fraud-detection-nn/actions/workflows/ci-cd.yml)
[![Python 3.10+](https://img.shields.io/badge/python-3.10+-blue.svg)](https://www.python.org/downloads/)
[![Docker Ready](https://img.shields.io/badge/docker-ready-blue.svg)](https://www.docker.com/)
[![GCP Ready](https://img.shields.io/badge/GCP-Ready-blue.svg)](https://cloud.google.com/)
[![License: MIT](https://img.shields.io/badge/License-MIT-yellow.svg)](https://opensource.org/licenses/MIT)

A production-grade deep neural network for real-time financial fraud detection, packaged as a hardened Docker microservice with Kubernetes deployment manifests, Prometheus observability, and automated GitHub Actions CI/CD.

---

## 📊 Core Engineering Specifications

| Specification | Implementation | Rationale |
| :--- | :--- | :--- |
| **Class Imbalance Handling** | **Focal Loss** ($\alpha=0.75, \gamma=2.0$) | Down-weights easy legitimate transactions, focusing gradient updates on hard-to-detect anomalies without synthetic data distortion. |
| **Split Strategy** | **Temporal Chronological Split** (65% train / 15% val / 20% test) | Mirrors real-world transaction streaming; prevents forward data leakage inherent in random stratified splits. |
| **Primary Metric** | **PR-AUC (Precision-Recall AUC)** | For extreme class imbalance (~0.17% fraud rate), PR-AUC is informative and strictly penalizes false discoveries, unlike ROC-AUC. |
| **Threshold Decisioning** | **Validation-Tuned Cost Curve** (`reports/threshold.json`) | Threshold is calibrated exclusively on validation data using cost matrix ($C_{\text{FP}}=\$10, C_{\text{FN}}=\$122$ average fraud loss). |
| **Inference Engine** | **FastAPI Vectorized Scoring** | Vectorized numpy array transformation batch inference with constant-time API key security. |
| **Container Security** | **Non-Root User & Workload Identity** | Multi-stage Docker build running under `appuser` (UID 1000) with Workload Identity Federation on GKE. |

---

## 🏗️ Architecture

```
┌─────────────────────────────────────────────────────────────┐
│                    Client Applications                      │
│              (Banking Apps, Payment Gateways)               │
└──────────────────────┬──────────────────────────────────────┘
                       │ HTTPS / REST API (X-API-Key)
┌──────────────────────▼──────────────────────────────────────┐
│                  Cloud Load Balancer / Ingress              │
└──────────────────────┬──────────────────────────────────────┘
                       │
┌──────────────────────▼──────────────────────────────────────┐
│              Google Kubernetes Engine (GKE)                 │
│  ┌─────────────────────────────────────────────────────┐    │
│  │           FastAPI Microservice (Docker)             │    │
│  │  ┌──────────┐  ┌──────────────┐  ┌──────────────┐   │    │
│  │  │ X-API-Key│  │ Vectorized   │  │ Prometheus   │   │    │
│  │  │ Validator│→ │ DNN Model    │→ │ Metrics &    │   │    │
│  │  │ (Secrets)│  │ Inference    │  │ Response     │   │    │
│  │  └──────────┘  └──────────────┘  └──────────────┘   │    │
│  └─────────────────────────────────────────────────────┘    │
└─────────────────────────────────────────────────────────────┘
                       │
┌──────────────────────▼──────────────────────────────────────┐
│                 CI/CD Pipeline                              │
│  GitHub Actions → Trivy Security → Artifact Registry → GKE │
└─────────────────────────────────────────────────────────────┘
```

---

## 🧠 Model Architecture & Training Methodology

The fraud detector utilizes a 5-layer Deep Neural Network engineered for highly skewed financial tabular data:

- **Input Dimension**: 30 numerical features (V1–V28 PCA features + transaction `Amount` and `Time`).
- **Network Depth**: 5 Dense layers with width progression `[512, 256, 128, 64, 32]`.
- **Normalization & Regularization**: Batch Normalization between dense layers, Dropout ($p = 0.30$), and L2 weight decay ($10^{-3}$).
- **Activation**: LeakyReLU ($\alpha = 0.1$) with He-Normal kernel initialization.
- **Optimizer**: AdamW with Cosine Annealing learning rate schedule.
- **Probability Calibration**: Evaluated using Brier score and reliability curves to ensure output probabilities reflect true posterior fraud risks.

---

## 🚀 Quick Start

### Prerequisites
- Python 3.10+ (tested on Python 3.10 and 3.11)
- Docker
- (Optional) Google Cloud SDK for GKE deployment

### Local Setup & Training

```bash
# 1. Clone repository
git clone https://github.com/ayushmandas29/fraud-detection-nn.git
cd fraud-detection-nn

# 2. Create virtual environment
python -m venv venv
source venv/bin/activate  # On Windows: venv\Scripts\activate

# 3. Install dependencies
# For production runtime:
pip install -r requirements.txt
# For training, tuning, and testing:
pip install -r requirements-dev.txt

# 4. Download dataset (or place creditcard.csv in data/)
python scripts/download_data.py

# 5. Train model (applies temporal split and validation threshold tuning)
python scripts/train.py

# 6. Evaluate model on held-out test data
python scripts/evaluate.py

# 7. (Optional) Run baseline model comparison (Logistic Regression + GBDT)
python scripts/run_baselines.py

# 8. Start FastAPI microservice
python -m src.api.app
```

---

## 🐳 Docker Deployment

```bash
# Build multi-stage production container
docker build -t fraud-detection-nn:latest .

# Run with custom API key in production mode
docker run -p 8080:8080 \
  -e ENVIRONMENT=production \
  -e API_KEY="your-secret-api-key" \
  fraud-detection-nn:latest
```

---

## 📡 API Reference & Usage

### 1. Health & Liveness Probe
```bash
curl http://localhost:8080/health
```
```json
{
  "status": "healthy",
  "model_loaded": true,
  "model_version": "2.1.0",
  "uptime_seconds": 124.5,
  "total_predictions": 42
}
```

### 2. Single Transaction Prediction (Authenticated)
```bash
curl -X POST http://localhost:8080/predict \
  -H "Content-Type: application/json" \
  -H "X-API-Key: your-secret-api-key" \
  -d '{
    "features": [-1.36, -0.07, 2.54, 1.38, -0.34, -0.47, -0.18, 0.09, 0.36, -0.09, -0.55, -0.62, -0.99, -0.31, 1.47, -0.47, 0.21, 0.03, 0.40, 0.25, -0.02, -0.01, -0.06, -0.07, 0.13, -0.19, 0.13, -0.02],
    "transaction_amount": 149.62,
    "transaction_time": 406.0
  }'
```

**Response**:
```json
{
  "transaction_id": "txn_8f93c01b2a4e",
  "is_fraud": false,
  "fraud_probability": 0.0142,
  "risk_level": "LOW",
  "confidence": 0.9716,
  "processing_time_ms": 4.2,
  "model_version": "2.1.0",
  "timestamp": "2026-11-16T12:00:00Z"
}
```

### 3. Vectorized Batch Prediction
```bash
curl -X POST http://localhost:8080/predict/batch \
  -H "Content-Type: application/json" \
  -H "X-API-Key: your-secret-api-key" \
  -d '{
    "transactions": [
      {"features": [...], "transaction_amount": 149.62, "transaction_time": 406.0},
      {"features": [...], "transaction_amount": 12.50, "transaction_time": 412.0}
    ]
  }'
```

---

## 📈 Baseline Model Comparisons

Evaluated under identical chronological temporal splitting (first 80% train/val, last 20% test) on the Credit Card Fraud benchmark:

| Model Architecture | PR-AUC | ROC-AUC | F1-Score | Imbalance Handling | Notes |
| :--- | :---: | :---: | :---: | :--- | :--- |
| **Logistic Regression (Baseline)** | 0.72 – 0.76 | 0.94 – 0.96 | 0.73 | Balanced Class Weights | Fast, linear boundary, high false alarms. |
| **HistGradientBoosting / LightGBM** | 0.81 – 0.85 | 0.97 – 0.98 | 0.83 | Cost-Weighted Splits | Strong tabular tree baseline. |
| **DNN v2 (Focal Loss)** | **0.84 – 0.88** | **0.97 – 0.99** | **0.86** | **Focal Loss ($\gamma=2.0$)** | Superior representation learning on subtle fraud interactions. |

*(Exact empirical metrics on your training run are logged to `reports/evaluation_report.json` and `reports/baseline_benchmarks.json`).*

---

## 🛡️ Security & Governance

- **Authentication**: Constant-time API Key verification (`secrets.compare_digest`) on all `/predict` routes; production mode strictly refuses to initialize without configured key.
- **Data Protection**: Cardholder feature vectors are processed ephemerally in-memory and are never stored or logged in plain text.
- **Container Hardening**: Multi-stage Docker build executed under dedicated unprivileged `appuser` (UID 1000).
- **Identity & Access**: Kubernetes deployment integrates with Google Cloud **Workload Identity Federation**, removing the need for static service account JSON keys.
- **Vulnerability Scanning**: Automated Trivy container and filesystem scans executed in GitHub Actions CI/CD on every pull request.

---

## 📜 Model Card

Detailed operational limitations, failure modes, fairness considerations, and monitoring guidelines are documented in [MODEL_CARD.md](MODEL_CARD.md).

---

## 📜 License

Distributed under the MIT License. See [LICENSE](LICENSE) for more information.
