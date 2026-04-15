"""
Evaluation Script
Evaluates a trained model on test data and generates reports.
Usage: python scripts/evaluate.py [--model-path PATH] [--synthetic]
"""

import os
import sys
import argparse
import logging

import yaml

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from src.data.data_loader import DataLoader
from src.data.preprocessing import DataPreprocessor
from src.model.network import FraudDetectionNetwork
from src.evaluation.evaluator import ModelEvaluator


def main():
    parser = argparse.ArgumentParser(description="Evaluate fraud detection model")
    parser.add_argument("--config", type=str, default="config/config.yaml")
    parser.add_argument("--model-path", type=str, default="models/fraud_detector_v2.1.keras")
    parser.add_argument("--scaler-path", type=str, default="models/scaler.joblib")
    parser.add_argument("--data-path", type=str, default=None)
    parser.add_argument("--synthetic", action="store_true")
    args = parser.parse_args()

    logging.basicConfig(
        level=logging.INFO,
        format="%(asctime)s | %(levelname)-8s | %(message)s",
    )
    logger = logging.getLogger(__name__)

    with open(args.config, "r") as f:
        config = yaml.safe_load(f)

    logger.info("=" * 60)
    logger.info("📊 MODEL EVALUATION")
    logger.info("=" * 60)

    # Load model
    network = FraudDetectionNetwork(config.get("model", {}))
    model = network.load(args.model_path)

    # Load scaler
    preprocessor = DataPreprocessor(config.get("preprocessing", {}))
    preprocessor.load_scaler(args.scaler_path)

    # Load test data
    if args.synthetic:
        from sklearn.model_selection import train_test_split
        X, y = DataLoader.generate_synthetic_data(n_samples=10000)
        _, X_test, _, y_test = train_test_split(
            X, y, test_size=0.2, random_state=42, stratify=y
        )
    else:
        loader = DataLoader(config.get("data", {}))
        splits = loader.load_and_split(args.data_path)
        X_test, y_test = splits["test"]

    # Preprocess
    X_test = preprocessor.preprocess_inference_data(X_test)

    # Evaluate
    evaluator = ModelEvaluator(config.get("evaluation", {}))
    results = evaluator.evaluate(model, X_test, y_test)

    # Save report
    os.makedirs("reports", exist_ok=True)
    evaluator.save_report(results)

    logger.info("\n✅ Evaluation complete. Report saved to reports/")
    return 0


if __name__ == "__main__":
    sys.exit(main())
