"""
Hyperparameter Tuning Script
Runs Optuna optimization to find the best model hyperparameters.
Usage: python scripts/tune_hyperparameters.py [--trials N] [--timeout S]
"""

import os
import sys
import argparse
import logging

import yaml
import numpy as np

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from src.data.data_loader import DataLoader
from src.data.preprocessing import DataPreprocessor
from src.model.hyperparameter_tuning import HyperparameterTuner
from src.model.network import FraudDetectionNetwork
from src.training.trainer import Trainer


def setup_logging(level: str = "INFO") -> None:
    logging.basicConfig(
        level=getattr(logging, level.upper()),
        format="%(asctime)s | %(levelname)-8s | %(name)s | %(message)s",
        datefmt="%Y-%m-%d %H:%M:%S",
    )


def main():
    parser = argparse.ArgumentParser(
        description="Hyperparameter tuning for Fraud Detection DNN"
    )
    parser.add_argument("--config", type=str, default="config/config.yaml")
    parser.add_argument("--trials", type=int, default=None)
    parser.add_argument("--timeout", type=int, default=None)
    parser.add_argument("--synthetic", action="store_true")
    parser.add_argument("--data-path", type=str, default=None)
    args = parser.parse_args()

    setup_logging("INFO")
    logger = logging.getLogger(__name__)

    logger.info("=" * 60)
    logger.info("🔧 HYPERPARAMETER TUNING")
    logger.info("=" * 60)

    # Load config
    with open(args.config, "r") as f:
        config = yaml.safe_load(f)

    tuning_config = config.get("tuning", {})
    if args.trials:
        tuning_config["n_trials"] = args.trials
    if args.timeout:
        tuning_config["timeout"] = args.timeout

    # Prepare data
    if args.synthetic:
        X, y = DataLoader.generate_synthetic_data(n_samples=20000)
        from sklearn.model_selection import train_test_split
        X_train, X_val, y_train, y_val = train_test_split(
            X, y, test_size=0.2, random_state=42, stratify=y
        )
    else:
        loader = DataLoader(config.get("data", {}))
        splits = loader.load_and_split(args.data_path)
        X_train, y_train = splits["train"]
        X_val, y_val = splits["val"]

    # Preprocess
    preprocessor = DataPreprocessor(config.get("preprocessing", {}))
    X_train, y_train = preprocessor.preprocess_training_data(X_train, y_train)
    X_val = preprocessor.preprocess_inference_data(X_val)

    # Run tuning
    tuner = HyperparameterTuner(tuning_config)
    best_params = tuner.optimize(X_train, y_train, X_val, y_val)

    # Save results
    os.makedirs("reports", exist_ok=True)
    tuner.save_study("reports/tuning_results.json")
    tuner.save_best_params_yaml("config/best_params.yaml")

    # Train final model with best params
    logger.info("\n" + "=" * 60)
    logger.info("🏆 TRAINING FINAL MODEL WITH BEST PARAMS")
    logger.info("=" * 60)

    network = FraudDetectionNetwork.build_from_trial_params(
        best_params, input_features=X_train.shape[1]
    )
    network.build()
    network.compile(
        learning_rate=best_params.get("learning_rate", 0.001),
        optimizer="adamw",
    )

    class_weights = network.get_class_weights(
        y_train,
        {"class_weights": {"auto_balance": False}},
    )

    import tensorflow as tf
    history = network.model.fit(
        X_train, y_train,
        validation_data=(X_val, y_val),
        epochs=100,
        batch_size=best_params.get("batch_size", 256),
        class_weight=class_weights,
        callbacks=[
            tf.keras.callbacks.EarlyStopping(
                monitor="val_auc_pr", patience=10,
                restore_best_weights=True, mode="max",
            ),
        ],
        verbose=1,
    )

    # Save best model
    os.makedirs("models", exist_ok=True)
    network.save("models/fraud_detector_v2.1.keras")
    preprocessor.save_scaler("models/scaler.joblib")

    best_auc_pr = max(history.history.get("val_auc_pr", [0]))
    logger.info(f"\n✅ Best model saved with val_auc_pr={best_auc_pr:.6f}")
    logger.info(f"Best params: {best_params}")

    return 0


if __name__ == "__main__":
    sys.exit(main())
