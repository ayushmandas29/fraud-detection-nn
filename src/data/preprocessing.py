"""
Data Preprocessing Module
Handles feature scaling, class imbalance, and outlier treatment
for the fraud detection pipeline.
"""

import logging
from typing import Tuple, Optional, Dict, Any

import numpy as np
import joblib
from sklearn.preprocessing import RobustScaler, StandardScaler, MinMaxScaler

logger = logging.getLogger(__name__)


class DataPreprocessor:
    """
    Preprocesses transaction data for the fraud detection model.
    
    Handles:
    - Feature scaling (Robust, Standard, MinMax)
    - Class imbalance via oversampling (optional, lazy-loaded)
    - Outlier detection and removal (optional, legitimate class only)
    """

    SCALERS = {
        "robust": RobustScaler,
        "standard": StandardScaler,
        "minmax": MinMaxScaler,
    }

    def __init__(self, config: Dict[str, Any]):
        """
        Initialize preprocessor with configuration.

        Args:
            config: Dictionary containing preprocessing parameters.
        """
        self.config = config
        self.scaling_method = config.get("scaling_method", "robust")
        self.handle_imbalance = config.get("handle_imbalance", True)
        self.sampling_strategy = config.get("sampling_strategy", "smote")
        self.smote_ratio = config.get("smote_ratio", 0.5)
        self.outlier_removal = config.get("outlier_removal", True)
        self.outlier_method = config.get("outlier_method", "iqr")
        self.outlier_threshold = config.get("outlier_threshold", 3.0)

        self.scaler = None
        self._fitted = False

    def fit_scaler(self, X: np.ndarray) -> "DataPreprocessor":
        """
        Fit the feature scaler on training data.

        Args:
            X: Training feature matrix.

        Returns:
            Self for method chaining.
        """
        scaler_class = self.SCALERS.get(self.scaling_method)
        if scaler_class is None:
            raise ValueError(
                f"Unknown scaling method: {self.scaling_method}. "
                f"Options: {list(self.SCALERS.keys())}"
            )

        self.scaler = scaler_class()
        self.scaler.fit(X)
        self._fitted = True

        logger.info(
            f"Fitted {self.scaling_method} scaler on {X.shape[0]} samples "
            f"with {X.shape[1]} features"
        )
        return self

    def transform(self, X: np.ndarray) -> np.ndarray:
        """
        Transform features using the fitted scaler.

        Args:
            X: Feature matrix to transform.

        Returns:
            Scaled feature matrix.

        Raises:
            RuntimeError: If scaler hasn't been fitted yet.
        """
        if not self._fitted:
            raise RuntimeError(
                "Scaler has not been fitted. Call fit_scaler() first."
            )

        X_scaled = self.scaler.transform(X)
        logger.debug(f"Transformed {X.shape[0]} samples")
        return X_scaled

    def fit_transform(self, X: np.ndarray) -> np.ndarray:
        """
        Fit scaler and transform features in one step.

        Args:
            X: Training feature matrix.

        Returns:
            Scaled feature matrix.
        """
        self.fit_scaler(X)
        return self.transform(X)

    def remove_outliers(
        self, X: np.ndarray, y: np.ndarray
    ) -> Tuple[np.ndarray, np.ndarray]:
        """
        Remove outliers from the dataset.

        Only removes outliers from the legitimate class to avoid
        losing valuable fraud samples.

        Args:
            X: Feature matrix.
            y: Target vector.

        Returns:
            Tuple of (cleaned X, cleaned y).
        """
        if not self.outlier_removal:
            return X, y

        original_size = len(X)

        if self.outlier_method == "iqr":
            mask = self._iqr_outlier_mask(X, y)
        elif self.outlier_method == "zscore":
            mask = self._zscore_outlier_mask(X, y)
        else:
            logger.warning(
                f"Unknown outlier method: {self.outlier_method}. Skipping."
            )
            return X, y

        X_clean = X[mask]
        y_clean = y[mask]

        removed = original_size - len(X_clean)
        logger.info(
            f"Outlier removal ({self.outlier_method}): "
            f"removed {removed} samples ({removed/original_size*100:.2f}%)"
        )

        return X_clean, y_clean

    def _iqr_outlier_mask(
        self, X: np.ndarray, y: np.ndarray
    ) -> np.ndarray:
        """Create mask for IQR-based outlier detection (legitimate class only)."""
        legit_mask = y == 0
        fraud_mask = y == 1

        Q1 = np.percentile(X[legit_mask], 25, axis=0)
        Q3 = np.percentile(X[legit_mask], 75, axis=0)
        IQR = Q3 - Q1

        lower = Q1 - self.outlier_threshold * IQR
        upper = Q3 + self.outlier_threshold * IQR

        # Only filter legitimate transactions
        legit_inlier = np.all((X >= lower) & (X <= upper), axis=1) | fraud_mask
        return legit_inlier

    def _zscore_outlier_mask(
        self, X: np.ndarray, y: np.ndarray
    ) -> np.ndarray:
        """Create mask for Z-score based outlier detection (legitimate class only)."""
        legit_mask = y == 0

        mean = np.mean(X[legit_mask], axis=0)
        std = np.std(X[legit_mask], axis=0) + 1e-8

        z_scores = np.abs((X - mean) / std)

        # Only filter legitimate transactions, keep all fraud
        fraud_mask = y == 1
        inlier_mask = np.all(z_scores < self.outlier_threshold, axis=1) | fraud_mask
        return inlier_mask

    def balance_classes(
        self, X: np.ndarray, y: np.ndarray
    ) -> Tuple[np.ndarray, np.ndarray]:
        """
        Handle class imbalance using oversampling techniques.
        Note: When using Focal Loss, handle_imbalance can be set to False
        to avoid synthetic sample artifacts and compounding imbalance mechanisms.

        Args:
            X: Feature matrix.
            y: Target vector.

        Returns:
            Tuple of (resampled X, resampled y).
        """
        if not self.handle_imbalance:
            logger.info("Imbalance handling in preprocessor disabled (handled via model loss/weights)")
            return X, y

        try:
            from imblearn.over_sampling import SMOTE, ADASYN, RandomOverSampler
            samplers = {
                "smote": SMOTE,
                "adasyn": ADASYN,
                "random_oversample": RandomOverSampler,
            }
        except ImportError:
            raise ImportError(
                "imbalanced-learn is required for SMOTE/ADASYN oversampling. "
                "Install it with 'pip install imbalanced-learn' or set "
                "handle_imbalance: false to rely on Focal Loss."
            )

        sampler_class = samplers.get(self.sampling_strategy)
        if sampler_class is None:
            raise ValueError(
                f"Unknown sampling strategy: {self.sampling_strategy}. "
                f"Options: {list(samplers.keys())}"
            )

        logger.info(
            f"Balancing classes using {self.sampling_strategy} "
            f"(ratio: {self.smote_ratio})"
        )

        before_fraud = int(y.sum())
        before_legit = len(y) - before_fraud

        if self.sampling_strategy in ("smote", "adasyn"):
            sampler = sampler_class(
                sampling_strategy=self.smote_ratio,
                random_state=42,
            )
        else:
            sampler = sampler_class(
                sampling_strategy=self.smote_ratio,
                random_state=42,
            )

        X_resampled, y_resampled = sampler.fit_resample(X, y)

        after_fraud = int(y_resampled.sum())
        after_legit = len(y_resampled) - after_fraud

        logger.info(
            f"  Before: {before_legit} legit, {before_fraud} fraud"
        )
        logger.info(
            f"  After:  {after_legit} legit, {after_fraud} fraud"
        )

        return X_resampled, y_resampled

    def preprocess_training_data(
        self, X: np.ndarray, y: np.ndarray
    ) -> Tuple[np.ndarray, np.ndarray]:
        """
        Full preprocessing pipeline for training data.

        Steps:
        1. Remove outliers
        2. Fit and transform features with scaler
        3. Balance classes with oversampling

        Args:
            X: Raw training features.
            y: Training labels.

        Returns:
            Tuple of (preprocessed X, preprocessed y).
        """
        logger.info("=" * 50)
        logger.info("Starting training data preprocessing")
        logger.info("=" * 50)

        # Step 1: Remove outliers
        X, y = self.remove_outliers(X, y)

        # Step 2: Scale features
        X = self.fit_transform(X)

        # Step 3: Balance classes
        X, y = self.balance_classes(X, y)

        logger.info(
            f"Preprocessing complete: {X.shape[0]} samples, "
            f"{X.shape[1]} features"
        )

        return X, y

    def preprocess_inference_data(self, X: np.ndarray) -> np.ndarray:
        """
        Preprocess data for inference (no balancing or outlier removal).

        Args:
            X: Raw features for prediction.

        Returns:
            Scaled feature matrix.

        Raises:
            RuntimeError: If scaler hasn't been fitted.
        """
        return self.transform(X)

    def save_scaler(self, filepath: str) -> None:
        """
        Save the fitted scaler to disk.

        Args:
            filepath: Path to save the scaler.
        """
        if not self._fitted:
            raise RuntimeError("Cannot save unfitted scaler.")

        joblib.dump(self.scaler, filepath)
        logger.info(f"Scaler saved to {filepath}")

    def load_scaler(self, filepath: str) -> None:
        """
        Load a previously fitted scaler from disk.

        Args:
            filepath: Path to the saved scaler.
        """
        self.scaler = joblib.load(filepath)
        self._fitted = True
        logger.info(f"Scaler loaded from {filepath}")

    def get_preprocessing_stats(self) -> Dict[str, Any]:
        """
        Get statistics about the preprocessing pipeline.

        Returns:
            Dictionary with preprocessing configuration and stats.
        """
        stats = {
            "scaling_method": self.scaling_method,
            "handle_imbalance": self.handle_imbalance,
            "sampling_strategy": self.sampling_strategy,
            "outlier_removal": self.outlier_removal,
            "outlier_method": self.outlier_method,
            "fitted": self._fitted,
        }

        if self._fitted and hasattr(self.scaler, "center_"):
            stats["scaler_center"] = self.scaler.center_.tolist()
        elif self._fitted and hasattr(self.scaler, "mean_"):
            stats["scaler_mean"] = self.scaler.mean_.tolist()

        return stats
