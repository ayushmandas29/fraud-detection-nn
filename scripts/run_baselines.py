"""
Script to run and evaluate baseline models (Logistic Regression + GBDT)
against the fraud detection neural network benchmark.
Usage: python scripts/run_baselines.py [--synthetic]
"""

import os
import sys
import argparse
import logging
import json

import yaml
import numpy as np
import pandas as pd

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from src.data.data_loader import DataLoader
from src.data.preprocessing import DataPreprocessor
from src.evaluation.evaluator import ModelEvaluator
from src.model.baselines import BaselineRunner


def main():
    parser = argparse.ArgumentParser(description="Run baseline models for comparison")
    parser.add_argument("--config", type=str, default="config/config.yaml")
    parser.add_argument("--synthetic", action="store_true")
    parser.add_argument("--data-path", type=str, default=None)
    args = parser.parse_args()

    logging.basicConfig(level=logging.INFO, format="%(asctime)s | %(levelname)-8s | %(message)s")
    logger = logging.getLogger(__name__)

    with open(args.config, "r") as f:
        config = yaml.safe_load(f)

    logger.info("=" * 60)
    logger.info("🌲 RUNNING BASELINE BENCHMARKS")
    logger.info("=" * 60)

    loader = DataLoader(config.get("data", {}))
    if args.synthetic or not os.path.exists(config.get("data", {}).get("raw_path", "data/creditcard.csv")):
        logger.info("Loading synthetic dataset for baseline benchmark...")
        X, y = DataLoader.generate_synthetic_data(n_samples=25000, n_features=30)
        cols = [f"V{i}" for i in range(1, 29)] + ["Amount", "Time"]
        df_synth = pd.DataFrame(X, columns=cols)
        df_synth["Time"] = np.sort(np.random.uniform(0, 172800, len(df_synth)))
        splits = loader.split_data(df_synth, pd.Series(y))
    else:
        splits = loader.load_and_split(args.data_path)

    preprocessor = DataPreprocessor(config.get("preprocessing", {}))
    X_train, y_train = splits["train"]
    X_val, y_val = splits["val"]
    X_test, y_test = splits["test"]

    # Preprocess
    X_train, y_train = preprocessor.preprocess_training_data(X_train, y_train)
    X_val = preprocessor.preprocess_inference_data(X_val)
    X_test = preprocessor.preprocess_inference_data(X_test)

    evaluator = ModelEvaluator(config.get("evaluation", {}))
    runner = BaselineRunner(config)

    # Train baselines and tune threshold on validation
    baseline_results = {}
    for name, model in runner.models.items():
        logger.info(f"Fitting {name}...")
        model.fit(X_train, y_train)
        
        # Tune threshold on val
        val_proba = model.predict_proba(X_val)[:, 1] if hasattr(model, "predict_proba") else model.decision_function(X_val)
        val_thresh = evaluator.tune_threshold_on_validation(y_val, val_proba, save_path=None)
        
        # Evaluate on test with validation-tuned threshold
        res = evaluator.evaluate(model, X_test, y_test, threshold=val_thresh)
        baseline_results[name] = res

    os.makedirs("reports", exist_ok=True)
    with open("reports/baseline_benchmarks.json", "w") as f:
        # Strip non-serializable elements
        serializable = {
            k: {
                "threshold": v["threshold"],
                "classification_metrics": v["classification_metrics"],
                "confusion_matrix": v["confusion_matrix"],
                "cost_analysis": v["cost_analysis"],
            }
            for k, v in baseline_results.items()
        }
        json.dump(serializable, f, indent=2)

    logger.info("\nBaseline results saved to reports/baseline_benchmarks.json")


if __name__ == "__main__":
    main()
