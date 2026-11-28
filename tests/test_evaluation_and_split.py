"""
Tests for evaluator, temporal split logic, and threshold tuning.
"""

import json
import os

import numpy as np
import pandas as pd
import pytest

from src.data.data_loader import DataLoader
from src.evaluation.evaluator import ModelEvaluator


class TestTemporalSplit:
    """Tests for temporal and stratified splitting."""

    def test_temporal_split_chronological_ordering(self):
        """Temporal split should split in strict chronological order."""
        n_samples = 1000
        n_features = 5
        X_data = np.random.randn(n_samples, n_features)
        time_col = np.linspace(0, 100000, n_samples)

        cols = [f"V{i}" for i in range(1, n_features)] + ["Time"]
        df = pd.DataFrame(X_data, columns=cols)
        df["Time"] = time_col
        y = pd.Series(np.random.randint(0, 2, n_samples))

        config = {
            "test_size": 0.2,
            "validation_size": 0.15,
            "split_strategy": "temporal",
        }
        loader = DataLoader(config)
        splits = loader.split_data(df, y)

        X_train, y_train = splits["train"]
        X_val, y_val = splits["val"]
        X_test, y_test = splits["test"]

        # Assert sample counts
        assert len(X_train) == 650
        assert len(X_val) == 150
        assert len(X_test) == 200

        # Assert time ordering: max(train_time) <= min(val_time) <= max(val_time) <= min(test_time)
        train_max_time = X_train[:, -1].max()
        val_min_time = X_val[:, -1].min()
        val_max_time = X_val[:, -1].max()
        test_min_time = X_test[:, -1].min()

        assert train_max_time <= val_min_time
        assert val_max_time <= test_min_time


class TestEvaluatorThresholdTuning:
    """Tests for threshold tuning on validation without test data leakage."""

    def test_threshold_tuned_on_val_only(self, tmp_path):
        """Threshold must be computed from validation predictions and applied to test."""
        thresh_file = str(tmp_path / "threshold.json")
        config = {
            "threshold": 0.5,
            "threshold_path": thresh_file,
            "cost_matrix": {
                "false_positive_cost": 10,
                "false_negative_cost": 120,
            },
        }
        evaluator = ModelEvaluator(config)

        # Synthetic validation predictions
        y_val = np.array([0] * 900 + [1] * 100)
        # Fraud probabilities: legit mostly low, fraud mostly high
        y_val_proba = np.concatenate(
            [
                np.random.beta(0.5, 5.0, size=900),
                np.random.beta(5.0, 1.0, size=100),
            ]
        )

        tuned_t = evaluator.tune_threshold_on_validation(y_val, y_val_proba, save_path=thresh_file)

        assert 0.01 <= tuned_t <= 0.99
        assert os.path.exists(thresh_file)

        with open(thresh_file, "r") as f:
            data = json.load(f)
            assert data["tuned_on"] == "validation"
            assert data["threshold"] == round(tuned_t, 4)

        # Evaluate on test with the validation threshold
        class DummyModel:
            def predict(self, X, verbose=0):
                return np.array([[0.8], [0.1]])

        X_dummy = np.zeros((2, 5))
        y_dummy = np.array([1, 0])

        results = evaluator.evaluate(DummyModel(), X_dummy, y_dummy)
        assert pytest.approx(results["threshold"], rel=1e-3) == tuned_t
        assert "brier_score" in results["classification_metrics"]
        assert "savings" in results["cost_analysis"]
        assert "projected_annual_savings" not in results["cost_analysis"]
