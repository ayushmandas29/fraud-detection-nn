"""
Training Pipeline Module
Orchestrates the full model training workflow including
data loading, preprocessing, model building, and training.
"""

import json
import logging
import os
import time
from datetime import datetime
from typing import Any, Dict, Optional, Tuple

import numpy as np
import tensorflow as tf

from src.data.data_loader import DataLoader
from src.data.preprocessing import DataPreprocessor
from src.evaluation.evaluator import ModelEvaluator
from src.model.network import FraudDetectionNetwork

logger = logging.getLogger(__name__)


class Trainer:
    """
    End-to-end training pipeline for the fraud detection model.

    Orchestrates data loading, preprocessing, model construction,
    training, and artifact saving. Tracks training metrics and
    produces detailed logs for model governance.
    """

    def __init__(self, config: Dict[str, Any]):
        """
        Initialize the training pipeline.

        Args:
            config: Full configuration dictionary with data, preprocessing,
                    model, and training sections.
        """
        self.config = config
        self.data_config = config.get("data", {})
        self.preprocess_config = config.get("preprocessing", {})
        self.model_config = config.get("model", {})
        self.training_config = config.get("training", {})

        self.data_loader = DataLoader(self.data_config)
        self.preprocessor = DataPreprocessor(self.preprocess_config)
        self.network = FraudDetectionNetwork(self.model_config)

        self.history: Any = None
        self.training_metadata: Dict[str, Any] = {}

    def prepare_data(
        self,
        data_path: Optional[str] = None,
        use_synthetic: bool = False,
    ) -> Dict[str, Tuple[np.ndarray, np.ndarray]]:
        """
        Load and preprocess data for training.

        Args:
            data_path: Optional path to data file.
            use_synthetic: If True, generate synthetic data for testing.

        Returns:
            Dictionary with preprocessed train/val/test splits.
        """
        logger.info("=" * 60)
        logger.info("PHASE 1: Data Preparation")
        logger.info("=" * 60)

        if use_synthetic:
            logger.info("Using synthetic data for training")
            import pandas as pd

            n_features = self.model_config.get("input_features", 30)
            X, y = DataLoader.generate_synthetic_data(
                n_samples=50000,
                n_features=n_features,
                fraud_ratio=0.017,
            )
            cols = (
                [f"V{i}" for i in range(1, n_features - 1)] + ["Amount", "Time"]
                if n_features >= 30
                else [f"V{i}" for i in range(1, n_features + 1)]
            )
            if len(cols) < n_features:
                cols = [f"feat_{i}" for i in range(n_features)]
            df_synth = pd.DataFrame(X, columns=cols[:n_features])
            if "Time" in df_synth.columns:
                df_synth["Time"] = np.sort(np.random.uniform(0, 172800, len(df_synth)))
            # Respect configured data split strategy (temporal or stratified)
            splits = self.data_loader.split_data(df_synth, pd.Series(y))
        else:
            splits = self.data_loader.load_and_split(data_path)

        # Preprocess training data (fit scaler + balance classes)
        X_train, y_train = splits["train"]
        X_train, y_train = self.preprocessor.preprocess_training_data(X_train, y_train)
        splits["train"] = (X_train, y_train)

        # Transform validation and test data (only scale, no balancing)
        X_val, y_val = splits["val"]
        X_val = self.preprocessor.preprocess_inference_data(X_val)
        splits["val"] = (X_val, y_val)

        X_test, y_test = splits["test"]
        X_test = self.preprocessor.preprocess_inference_data(X_test)
        splits["test"] = (X_test, y_test)

        # Store data stats
        self.training_metadata["data_stats"] = {
            "train_samples": len(splits["train"][0]),
            "val_samples": len(splits["val"][0]),
            "test_samples": len(splits["test"][0]),
            "train_fraud_ratio": float(splits["train"][1].mean()),
            "features": splits["train"][0].shape[1],
        }

        return splits

    def train(
        self,
        splits: Dict[str, Tuple[np.ndarray, np.ndarray]],
    ) -> tf.keras.callbacks.History:
        """
        Train the neural network model.

        Args:
            splits: Dictionary with train/val/test data splits.

        Returns:
            Keras training History object.
        """
        logger.info("=" * 60)
        logger.info("PHASE 2: Model Training")
        logger.info("=" * 60)

        X_train, y_train = splits["train"]
        X_val, y_val = splits["val"]

        # Build and compile model
        self.network.build()
        self.network.compile(
            learning_rate=self.training_config.get("learning_rate", 0.001),
            optimizer=self.training_config.get("optimizer", "adamw"),
        )

        # Print model summary
        logger.info("\nModel Architecture:")
        logger.info(self.network.summary())

        # Get callbacks and class weights
        training_callbacks = self.network.get_callbacks(self.training_config)
        class_weights = self.network.get_class_weights(y_train, self.training_config)

        # Ensure checkpoint directory exists
        ckpt_path = self.training_config.get("checkpoint", {}).get("save_path", "models/checkpoints/best.keras")
        if (
            ckpt_path.endswith("/")
            or ckpt_path.endswith("\\")
            or (os.path.exists(ckpt_path) and os.path.isdir(ckpt_path))
        ):
            ckpt_path = os.path.join(ckpt_path, "best.keras")
        os.makedirs(os.path.dirname(os.path.abspath(ckpt_path)), exist_ok=True)

        # Train
        start_time = time.time()

        self.history = self.network.model.fit(
            X_train,
            y_train,
            validation_data=(X_val, y_val),
            epochs=self.training_config.get("epochs", 100),
            batch_size=self.training_config.get("batch_size", 256),
            class_weight=class_weights,
            callbacks=training_callbacks,
            verbose=1,
        )

        training_time = time.time() - start_time

        # Evaluate on validation set to find and save optimal threshold
        evaluator = ModelEvaluator(self.config.get("evaluation", {}))
        val_preds_proba = self.network.model.predict(X_val, verbose=0).flatten()
        optimal_threshold = evaluator.tune_threshold_on_validation(
            y_val, val_preds_proba, save_path="reports/threshold.json"
        )

        # Log training results
        best_epoch_pr = int(np.argmax(self.history.history.get("val_auc_pr", [0])))
        best_val_auc_pr = float(self.history.history.get("val_auc_pr", [0])[best_epoch_pr])
        best_val_auc_roc = float(self.history.history.get("val_auc", [0])[best_epoch_pr])

        self.training_metadata["training_results"] = {
            "total_epochs": len(self.history.history["loss"]),
            "best_epoch": best_epoch_pr,
            "best_val_auc_pr": best_val_auc_pr,
            "best_val_auc_roc": best_val_auc_roc,
            "optimal_threshold": float(optimal_threshold),
            "final_train_loss": float(self.history.history["loss"][-1]),
            "final_val_loss": float(self.history.history["val_loss"][-1]),
            "training_time_seconds": round(training_time, 2),
            "timestamp": datetime.utcnow().isoformat() + "Z",
        }

        logger.info(f"\nTraining completed in {training_time:.1f}s")
        logger.info(f"Best epoch: {best_epoch_pr}")
        logger.info(f"Best val AUC-PR: {best_val_auc_pr:.6f}")
        logger.info(f"Best val AUC-ROC: {best_val_auc_roc:.6f}")
        logger.info(f"Validation-tuned threshold: {optimal_threshold:.4f}")

        return self.history

    def save_artifacts(
        self,
        model_path: str = "models/fraud_detector_v2.1.keras",
        scaler_path: str = "models/scaler.joblib",
        metadata_path: str = "models/training_metadata.json",
    ) -> None:
        """
        Save all training artifacts to disk.

        Args:
            model_path: Path to save the trained model.
            scaler_path: Path to save the fitted scaler.
            metadata_path: Path to save training metadata.
        """
        logger.info("=" * 60)
        logger.info("PHASE 3: Saving Artifacts")
        logger.info("=" * 60)

        # Create directories
        for path in [model_path, scaler_path, metadata_path]:
            os.makedirs(os.path.dirname(path), exist_ok=True)

        # Save model
        self.network.save(model_path)

        # Save scaler
        self.preprocessor.save_scaler(scaler_path)

        # Save metadata
        self.training_metadata["model_config"] = self.model_config
        self.training_metadata["training_config"] = {
            k: v for k, v in self.training_config.items() if not isinstance(v, (np.ndarray, np.generic))
        }
        self.training_metadata["version"] = self.config.get("project", {}).get("version", "unknown")

        with open(metadata_path, "w") as f:
            json.dump(self.training_metadata, f, indent=2, default=str)

        logger.info(f"Model saved to: {model_path}")
        logger.info(f"Scaler saved to: {scaler_path}")
        logger.info(f"Metadata saved to: {metadata_path}")

    def run(
        self,
        data_path: Optional[str] = None,
        use_synthetic: bool = False,
        save: bool = True,
    ) -> Dict[str, Any]:
        """
        Execute the full training pipeline.

        Args:
            data_path: Optional path to data file.
            use_synthetic: Use synthetic data for testing.
            save: Whether to save artifacts after training.

        Returns:
            Training metadata dictionary.
        """
        logger.info("🚀 Starting Fraud Detection Model Training Pipeline")
        pipeline_start = time.time()

        # Phase 1: Data preparation
        splits = self.prepare_data(data_path, use_synthetic)

        # Phase 2: Training
        self.train(splits)

        # Phase 3: Save artifacts
        if save:
            self.save_artifacts()

        total_time = time.time() - pipeline_start
        self.training_metadata["total_pipeline_time"] = round(total_time, 2)

        logger.info(f"\n✅ Pipeline completed in {total_time:.1f}s")

        return self.training_metadata
