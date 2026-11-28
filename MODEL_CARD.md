# 📋 Model Card: Fraud Detection Neural Network (v2.1)

Based on the [Model Cards for Model Reporting](https://arxiv.org/abs/1810.03993) framework (Mitchell et al., 2019).

---

## 1. Model Details

- **Model Name**: Fraud Detection Deep Neural Network
- **Version**: 2.1.0
- **Model Type**: Supervised Binary Classification Deep Neural Network (DNN)
- **Framework**: TensorFlow 2.16+ / Keras
- **Architecture**:
  - Input Layer: 30 numerical features (V1–V28 PCA features + normalized Amount and Time)
  - Hidden Layers: 5 Dense layers with width progression `[512, 256, 128, 64, 32]`
  - Normalization & Regularization: Batch Normalization on hidden layers, Dropout (0.30), L2 weight decay ($10^{-3}$)
  - Activation: LeakyReLU ($\alpha = 0.1$) with He-Normal kernel initialization
  - Output Layer: Sigmoid activation producing calibrated fraud probability $p \in [0, 1]$
  - Imbalance Handling: **Focal Loss** ($\alpha = 0.75, \gamma = 2.0$) down-weighting easy legitimate transactions and concentrating gradient updates on hard-to-classify fraudulent anomalies.
- **Maintainers**: Ayushman Das ([@ayushmandas29](https://github.com/ayushmandas29))
- **License**: MIT License

---

## 2. Intended Use

### Primary Intended Uses
- Real-time scoring of electronic credit card and payment gateway transactions.
- Automated triage into risk categories:
  - `LOW` ($p < 0.30$): Auto-approve transaction.
  - `MEDIUM` ($0.30 \le p < 0.60$): Secondary step-up verification (e.g., 3D Secure / SMS OTP).
  - `HIGH` ($0.60 \le p < 0.85$): Route to manual review queue.
  - `CRITICAL` ($p \ge 0.85$): Decline or immediate hold.

### Out-of-Scope & Unintended Uses
- **Anti-Money Laundering (AML)** multi-hop graph network detection (requires graph neural networks and account-level relationship topologies).
- User identification or identity verification.
- Decisioning on offline, cash, or unverified manual ledger transactions.

---

## 3. Data & Split Strategy

- **Dataset**: Credit Card Fraud Detection benchmark (ULB Machine Learning Group).
  - Total Transactions: 284,807
  - Fraudulent Transactions: 492 ($0.172\%$)
  - Feature Dimensions: 30 (V1 through V28 derived from PCA due to confidentiality, plus transaction `Time` and `Amount`).
- **Data Split Methodology**:
  - **Temporal Splitting**: Chronological partitioning based on transaction timestamp:
    - **Training Set (65%)**: First ~185,124 transactions.
    - **Validation Set (15%)**: Next ~42,721 transactions (used exclusively for early stopping, hyperparameter tuning, and decision threshold calibration).
    - **Test Set (20%)**: Final ~56,962 transactions (held-out out-of-time evaluation).
  - *Rationale*: Random stratified splits introduce temporal data leakage in transaction streams where fraudulent patterns evolve chronologically. Temporal splitting reflects real-world production deployment.

---

## 4. Evaluation & Metrics

Because fraud occurrence is highly imbalanced ($~1:578$), traditional accuracy is deceptive (a dummy model predicting all transactions legitimate attains $99.83\%$ accuracy while missing $100\%$ of fraud).

The primary evaluation criteria are:
1. **Precision-Recall AUC (PR-AUC)**: Area under the Precision-Recall curve, directly quantifying the tradeoff between false discovery and fraud interception.
2. **ROC-AUC**: True positive rate vs false positive rate across all discrimination thresholds.
3. **Cost-Sensitive Expected Value**:
   $$\text{Expected Cost} = (\text{FP} \times C_{\text{FP}}) + (\text{FN} \times C_{\text{FN}})$$
   - $C_{\text{FP}} = \$10$: Friction, notification, and manual investigation cost of a false alarm.
   - $C_{\text{FN}} = \$122$: Average financial loss from an undetected fraudulent transaction based on empirical dataset distribution.
4. **Brier Score**: Measures probability calibration accuracy ($(\hat{p} - y)^2$).
5. **Decision Threshold**: Tuned on validation data cost curve and applied to test inference.

---

## 5. Limitations & Caveats

- **Concept Drift**: Attack vectors change dynamically as fraud syndicates alter charge amounts, card types, and timing patterns. The static model must be paired with drift detection and scheduled retraining.
- **PCA Feature Opacity**: V1–V28 features are anonymized PCA projections; individual feature interpretations cannot be directly translated into merchant categories or user geolocations without original upstream schema access.
- **Class Imbalance Sensitivity**: If false positive rates spike, legitimate cardholders face transaction decline frustration. Threshold selection must balance risk appetite with user experience.

---

## 6. Failure Modes & Mitigations

| Failure Mode | Impact | Mitigation Strategy |
| :--- | :--- | :--- |
| **Out-of-Distribution Amount** | Extreme transaction amounts ($>\$10,000$) may skew sigmoid probabilities. | Robust feature scaling with median/IQR clamping; rule-based circuit breaker for extreme anomalies. |
| **Bursts of Micro-transactions** | Rapid card testing attacks ($<\$1.00$) mimicking standard low-risk traffic. | Velocity feature aggregation in upstream feature store before model inference. |
| **Model Inaccessibility** | Network timeout or container failure during API invocation. | Graceful degradation to rule-based fallback; Kubernetes multi-replica pod autoscaling and health probes. |
| **Adversarial Drift** | Gradual erosion of precision over 3–6 months. | Prometheus inference telemetry tracking prediction distributions and divergence against baseline. |

---

## 7. Ethical Considerations

- **Fairness & Bias**: The dataset contains no personal identifiers (PII), demographics, race, gender, or age features, drastically reducing the risk of demographic disparate impact.
- **Privacy**: All transaction payloads are processed ephemerally in-memory; raw transaction vectors are never logged or stored in plain text.
