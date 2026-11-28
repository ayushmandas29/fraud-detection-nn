"""
Unit tests for data preprocessing pipeline.
"""

import numpy as np
import pytest

from src.data.data_loader import DataLoader
from src.data.preprocessing import DataPreprocessor


class TestDataPreprocessor:
    """Tests for the DataPreprocessor class."""

    @pytest.fixture
    def config(self):
        return {
            "scaling_method": "robust",
            "handle_imbalance": False,
            "sampling_strategy": "smote",
            "smote_ratio": 0.5,
            "outlier_removal": True,
            "outlier_method": "iqr",
            "outlier_threshold": 3.0,
        }

    @pytest.fixture
    def preprocessor(self, config):
        return DataPreprocessor(config)

    @pytest.fixture
    def sample_data(self):
        """Generate sample imbalanced data."""
        np.random.seed(42)
        X_legit = np.random.randn(950, 10)
        X_fraud = np.random.randn(50, 10) + 2.0
        X = np.vstack([X_legit, X_fraud])
        y = np.array([0] * 950 + [1] * 50)
        indices = np.random.permutation(len(X))
        return X[indices], y[indices]

    def test_fit_scaler(self, preprocessor, sample_data):
        """Scaler should fit without errors."""
        X, _ = sample_data
        preprocessor.fit_scaler(X)
        assert preprocessor._fitted is True

    def test_transform_shape(self, preprocessor, sample_data):
        """Transform should preserve shape."""
        X, _ = sample_data
        preprocessor.fit_scaler(X)
        X_scaled = preprocessor.transform(X)
        assert X_scaled.shape == X.shape

    def test_transform_without_fit_raises(self, preprocessor, sample_data):
        """Transform without fit should raise RuntimeError."""
        X, _ = sample_data
        with pytest.raises(RuntimeError):
            preprocessor.transform(X)

    def test_fit_transform(self, preprocessor, sample_data):
        """fit_transform should work in one step."""
        X, _ = sample_data
        X_scaled = preprocessor.fit_transform(X)
        assert X_scaled.shape == X.shape
        assert preprocessor._fitted is True

    def test_scaling_normalizes_data(self, preprocessor, sample_data):
        """Scaled data should have different distribution than raw."""
        X, _ = sample_data
        X_scaled = preprocessor.fit_transform(X)
        assert not np.allclose(X, X_scaled)

    def test_remove_outliers(self, preprocessor, sample_data):
        """Outlier removal should reduce sample count."""
        X, y = sample_data
        # Add extreme outliers to legitimate class
        X[0] = np.ones(10) * 100
        X[1] = np.ones(10) * -100
        X_clean, y_clean = preprocessor.remove_outliers(X, y)
        assert len(X_clean) <= len(X)

    def test_outlier_removal_preserves_fraud(self, preprocessor):
        """Outlier removal should not remove fraud samples."""
        np.random.seed(42)
        X = np.random.randn(100, 5)
        y = np.array([0] * 90 + [1] * 10)
        # Make fraud look like outliers
        X[90:] = np.ones((10, 5)) * 50
        X_clean, y_clean = preprocessor.remove_outliers(X, y)
        assert y_clean.sum() == 10  # All fraud preserved

    def test_balance_classes_smote(self, config, sample_data):
        """SMOTE should increase fraud samples when enabled and imblearn available."""
        pytest.importorskip("imblearn")
        config["handle_imbalance"] = True
        preprocessor = DataPreprocessor(config)
        X, y = sample_data
        preprocessor.fit_scaler(X)
        X_scaled = preprocessor.transform(X)
        X_bal, y_bal = preprocessor.balance_classes(X_scaled, y)
        assert y_bal.sum() > y.sum()

    def test_balance_classes_disabled(self, config, sample_data):
        """Balancing should be skipped when disabled."""
        config["handle_imbalance"] = False
        preprocessor = DataPreprocessor(config)
        X, y = sample_data
        X_bal, y_bal = preprocessor.balance_classes(X, y)
        assert len(X_bal) == len(X)

    def test_full_preprocessing_pipeline(self, preprocessor, sample_data):
        """Full pipeline should run without errors."""
        X, y = sample_data
        X_proc, y_proc = preprocessor.preprocess_training_data(X, y)
        assert X_proc.shape[1] == X.shape[1]
        assert len(X_proc) == len(y_proc)

    def test_inference_preprocessing(self, preprocessor, sample_data):
        """Inference preprocessing should only scale."""
        X, y = sample_data
        preprocessor.fit_scaler(X)
        X_inf = preprocessor.preprocess_inference_data(X[:5])
        assert X_inf.shape == (5, X.shape[1])

    def test_save_load_scaler(self, preprocessor, sample_data, tmp_path):
        """Scaler should be saveable and loadable."""
        X, _ = sample_data
        preprocessor.fit_scaler(X)

        path = str(tmp_path / "test_scaler.joblib")
        preprocessor.save_scaler(path)

        new_preprocessor = DataPreprocessor({"scaling_method": "robust"})
        new_preprocessor.load_scaler(path)
        assert new_preprocessor._fitted is True

        # Results should match
        X_orig = preprocessor.transform(X[:5])
        X_loaded = new_preprocessor.transform(X[:5])
        np.testing.assert_array_almost_equal(X_orig, X_loaded)

    def test_preprocessing_stats(self, preprocessor, sample_data):
        """Should return valid preprocessing stats."""
        X, _ = sample_data
        preprocessor.fit_scaler(X)
        stats = preprocessor.get_preprocessing_stats()
        assert stats["fitted"] is True
        assert stats["scaling_method"] == "robust"

    def test_different_scalers(self, sample_data):
        """All scaler types should work."""
        X, y = sample_data
        for method in ["robust", "standard", "minmax"]:
            pp = DataPreprocessor(
                {
                    "scaling_method": method,
                    "handle_imbalance": False,
                    "outlier_removal": False,
                }
            )
            X_scaled = pp.fit_transform(X)
            assert X_scaled.shape == X.shape

    def test_zscore_outlier_method(self, sample_data):
        """Z-score outlier detection should work."""
        X, y = sample_data
        pp = DataPreprocessor({"outlier_method": "zscore", "outlier_threshold": 3.0})
        X_clean, y_clean = pp.remove_outliers(X, y)
        assert len(X_clean) <= len(X)


class TestDataLoader:
    """Tests for the DataLoader class."""

    @pytest.fixture
    def config(self):
        return {
            "test_size": 0.2,
            "validation_size": 0.15,
            "random_state": 42,
            "target_column": "Class",
        }

    @pytest.fixture
    def loader(self, config):
        return DataLoader(config)

    def test_generate_synthetic_data(self):
        """Synthetic data generation should work."""
        X, y = DataLoader.generate_synthetic_data(n_samples=1000, n_features=30, fraud_ratio=0.02)
        assert X.shape == (1000, 30)
        assert y.shape == (1000,)
        assert y.sum() == 20  # 2% fraud

    def test_synthetic_data_has_class_separation(self):
        """Synthetic fraud and legit should have different distributions."""
        X, y = DataLoader.generate_synthetic_data(n_samples=5000)
        fraud_mean = X[y == 1].mean()
        legit_mean = X[y == 0].mean()
        assert fraud_mean != legit_mean

    def test_split_ratios(self, loader):
        """Splits should have approximately correct ratios."""
        X, y = DataLoader.generate_synthetic_data(n_samples=10000)
        import pandas as pd

        df_X = pd.DataFrame(X, columns=[f"V{i}" for i in range(1, 31)])
        df_y = pd.Series(y, name="Class")
        splits = loader.split_data(df_X, df_y)

        total = sum(len(s[0]) for s in splits.values())
        test_ratio = len(splits["test"][0]) / total
        assert 0.15 < test_ratio < 0.25

    def test_split_preserves_samples(self, loader):
        """Total samples should be preserved after splitting."""
        X, y = DataLoader.generate_synthetic_data(n_samples=1000)
        import pandas as pd

        df_X = pd.DataFrame(X, columns=[f"V{i}" for i in range(1, 31)])
        df_y = pd.Series(y, name="Class")
        splits = loader.split_data(df_X, df_y)

        total = sum(len(s[0]) for s in splits.values())
        assert total == 1000
