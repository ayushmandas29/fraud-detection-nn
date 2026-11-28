"""
Data Loading Module
Handles loading, validation, and splitting of the credit card fraud dataset.
"""

import os
import logging
from typing import Tuple, Optional, Dict, Any

import numpy as np
import pandas as pd
from sklearn.model_selection import train_test_split

logger = logging.getLogger(__name__)


class DataLoader:
    """
    Loads and splits the credit card fraud dataset.
    
    Supports loading from CSV files and handles train/validation/test splits
    with stratification to preserve class distribution.
    """

    def __init__(self, config: Dict[str, Any]):
        """
        Initialize DataLoader with configuration.

        Args:
            config: Dictionary containing data configuration parameters.
        """
        self.config = config
        self.raw_path = config.get("raw_path", "data/creditcard.csv")
        self.test_size = config.get("test_size", 0.2)
        self.val_size = config.get("validation_size", 0.15)
        self.random_state = config.get("random_state", 42)
        self.split_strategy = config.get("split_strategy", "temporal")
        self.feature_columns = config.get("feature_columns", None)
        self.target_column = config.get("target_column", "Class")

    def load_raw_data(self, filepath: Optional[str] = None) -> pd.DataFrame:
        """
        Load raw dataset from CSV file.

        Args:
            filepath: Optional path to CSV file. Uses config path if not provided.

        Returns:
            DataFrame containing the raw dataset.

        Raises:
            FileNotFoundError: If the dataset file doesn't exist.
            ValueError: If the dataset is empty or missing required columns.
        """
        path = filepath or self.raw_path

        if not os.path.exists(path):
            raise FileNotFoundError(
                f"Dataset not found at '{path}'. "
                f"Run 'python scripts/download_data.py' to download it."
            )

        logger.info(f"Loading dataset from {path}")
        df = pd.read_csv(path)

        if df.empty:
            raise ValueError("Dataset is empty.")

        if self.target_column not in df.columns:
            raise ValueError(
                f"Target column '{self.target_column}' not found in dataset. "
                f"Available columns: {list(df.columns)}"
            )

        logger.info(
            f"Loaded dataset: {df.shape[0]} samples, {df.shape[1]} features"
        )
        self._log_class_distribution(df)

        return df

    def _log_class_distribution(self, df: pd.DataFrame) -> None:
        """Log the class distribution of the dataset."""
        class_counts = df[self.target_column].value_counts()
        total = len(df)
        for cls, count in class_counts.items():
            pct = (count / total) * 100
            label = "Fraud" if cls == 1 else "Legitimate"
            logger.info(f"  {label} (Class {cls}): {count} ({pct:.4f}%)")

    def get_features_and_target(
        self, df: pd.DataFrame
    ) -> Tuple[pd.DataFrame, pd.Series]:
        """
        Extract feature matrix and target vector from DataFrame.

        Args:
            df: Input DataFrame.

        Returns:
            Tuple of (features DataFrame, target Series).
        """
        if self.feature_columns:
            available = [c for c in self.feature_columns if c in df.columns]
            if len(available) < len(self.feature_columns):
                missing = set(self.feature_columns) - set(available)
                logger.warning(f"Missing feature columns: {missing}")
            X = df[available]
        else:
            X = df.drop(columns=[self.target_column])

        y = df[self.target_column]

        logger.info(f"Features shape: {X.shape}, Target shape: {y.shape}")
        return X, y

    def split_data(
        self,
        X: pd.DataFrame,
        y: pd.Series,
    ) -> Dict[str, Tuple[np.ndarray, np.ndarray]]:
        """
        Split data into train, validation, and test sets.
        Supports both temporal splitting (chronological order) and stratified random splitting.

        Args:
            X: Feature matrix.
            y: Target vector.

        Returns:
            Dictionary with 'train', 'val', 'test' keys, each containing
            a tuple of (X, y) arrays.
        """
        logger.info(
            f"Splitting data ({self.split_strategy}): test={self.test_size}, "
            f"val={self.val_size}, seed={self.random_state}"
        )

        if self.split_strategy == "temporal":
            # If 'Time' feature exists in X or as index, ensure chronological ordering
            if "Time" in X.columns:
                sort_indices = np.argsort(X["Time"].values)
                X_ordered = X.iloc[sort_indices]
                y_ordered = y.iloc[sort_indices]
            else:
                X_ordered = X
                y_ordered = y

            n = len(X_ordered)
            n_test = int(n * self.test_size)
            n_val = int(n * self.val_size)
            n_train = n - n_val - n_test

            X_train = X_ordered.iloc[:n_train]
            y_train = y_ordered.iloc[:n_train]
            X_val = X_ordered.iloc[n_train:n_train + n_val]
            y_val = y_ordered.iloc[n_train:n_train + n_val]
            X_test = X_ordered.iloc[n_train + n_val:]
            y_test = y_ordered.iloc[n_train + n_val:]

            splits = {
                "train": (X_train.values, y_train.values),
                "val": (X_val.values, y_val.values),
                "test": (X_test.values, y_test.values),
            }
        else:
            # Stratified random split
            X_temp, X_test, y_temp, y_test = train_test_split(
                X,
                y,
                test_size=self.test_size,
                random_state=self.random_state,
                stratify=y,
            )

            val_ratio = self.val_size / (1 - self.test_size)
            X_train, X_val, y_train, y_val = train_test_split(
                X_temp,
                y_temp,
                test_size=val_ratio,
                random_state=self.random_state,
                stratify=y_temp,
            )

            splits = {
                "train": (X_train.values, y_train.values),
                "val": (X_val.values, y_val.values),
                "test": (X_test.values, y_test.values),
            }

        for name, (X_split, y_split) in splits.items():
            fraud_count = int(y_split.sum())
            total = len(y_split)
            fraud_pct = (fraud_count / total * 100) if total > 0 else 0.0
            logger.info(
                f"  {name}: {total} samples "
                f"({fraud_count} fraud [{fraud_pct:.3f}%], {total - fraud_count} legitimate)"
            )

        return splits

    def load_and_split(
        self, filepath: Optional[str] = None
    ) -> Dict[str, Tuple[np.ndarray, np.ndarray]]:
        """
        Full pipeline: load data, extract features, and split.

        Args:
            filepath: Optional path to CSV file.

        Returns:
            Dictionary with train/val/test splits.
        """
        df = self.load_raw_data(filepath)
        X, y = self.get_features_and_target(df)
        return self.split_data(X, y)

    @staticmethod
    def generate_synthetic_data(
        n_samples: int = 10000,
        n_features: int = 30,
        fraud_ratio: float = 0.017,
        random_state: int = 42,
    ) -> Tuple[np.ndarray, np.ndarray]:
        """
        Generate synthetic fraud detection data for testing purposes.

        Creates data that mimics the statistical properties of real
        credit card fraud data with PCA-transformed features.

        Args:
            n_samples: Total number of samples to generate.
            n_features: Number of features.
            fraud_ratio: Proportion of fraudulent transactions.
            random_state: Random seed for reproducibility.

        Returns:
            Tuple of (features array, labels array).
        """
        np.random.seed(random_state)

        n_fraud = int(n_samples * fraud_ratio)
        n_legit = n_samples - n_fraud

        # Generate legitimate transactions (centered around 0)
        X_legit = np.random.randn(n_legit, n_features) * 1.5
        y_legit = np.zeros(n_legit)

        # Generate fraud transactions (shifted distribution)
        X_fraud = np.random.randn(n_fraud, n_features) * 2.0 + 1.5
        # Make some features more discriminative
        X_fraud[:, 0] *= 3.0
        X_fraud[:, 1] *= -2.5
        X_fraud[:, 2] += 2.0
        y_fraud = np.ones(n_fraud)

        X = np.vstack([X_legit, X_fraud])
        y = np.concatenate([y_legit, y_fraud])

        # Shuffle
        indices = np.random.permutation(len(X))
        X = X[indices]
        y = y[indices]

        logger.info(
            f"Generated synthetic data: {n_samples} samples, "
            f"{n_fraud} fraud ({fraud_ratio*100:.1f}%)"
        )

        return X, y
