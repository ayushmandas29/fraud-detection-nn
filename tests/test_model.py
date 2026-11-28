"""
Unit tests for the Fraud Detection Neural Network model.
"""

import numpy as np
import pytest
import tensorflow as tf

from src.model.network import CosineAnnealingSchedule, FraudDetectionNetwork, focal_loss


class TestFocalLoss:
    """Tests for the focal loss function."""

    def test_focal_loss_returns_callable(self):
        """Focal loss factory should return a callable."""
        loss_fn = focal_loss(alpha=0.75, gamma=2.0)
        assert callable(loss_fn)

    def test_focal_loss_output_shape(self):
        """Focal loss should return a scalar."""
        loss_fn = focal_loss(alpha=0.75, gamma=2.0)
        y_true = tf.constant([0.0, 1.0, 0.0, 1.0])
        y_pred = tf.constant([0.1, 0.9, 0.2, 0.8])
        result = loss_fn(y_true, y_pred)
        assert result.shape == ()

    def test_focal_loss_perfect_predictions(self):
        """Loss should be low for correct predictions."""
        loss_fn = focal_loss(alpha=0.75, gamma=2.0)
        y_true = tf.constant([0.0, 1.0, 0.0, 1.0])
        y_pred = tf.constant([0.01, 0.99, 0.01, 0.99])
        result = loss_fn(y_true, y_pred).numpy()
        assert result < 0.1

    def test_focal_loss_bad_predictions(self):
        """Loss should be high for wrong predictions."""
        loss_fn = focal_loss(alpha=0.75, gamma=2.0)
        y_true = tf.constant([0.0, 1.0, 0.0, 1.0])
        y_pred = tf.constant([0.99, 0.01, 0.99, 0.01])
        result = loss_fn(y_true, y_pred).numpy()
        assert result > 0.5

    def test_focal_loss_is_non_negative(self):
        """Focal loss should always be non-negative."""
        loss_fn = focal_loss(alpha=0.75, gamma=2.0)
        y_true = tf.constant([0.0, 1.0, 0.0])
        y_pred = tf.constant([0.5, 0.5, 0.5])
        result = loss_fn(y_true, y_pred).numpy()
        assert result >= 0


class TestFraudDetectionNetwork:
    """Tests for the neural network architecture."""

    @pytest.fixture
    def default_config(self):
        """Default model configuration for testing."""
        return {
            "input_features": 30,
            "hidden_layers": [64, 32, 16],
            "dropout_rate": 0.3,
            "batch_normalization": True,
            "l2_regularization": 0.001,
            "kernel_initializer": "he_normal",
            "focal_loss": {"alpha": 0.75, "gamma": 2.0},
        }

    @pytest.fixture
    def network(self, default_config):
        """Create a network instance for testing."""
        return FraudDetectionNetwork(default_config)

    def test_build_returns_model(self, network):
        """Build should return a Keras model."""
        model = network.build()
        assert isinstance(model, tf.keras.Model)

    def test_model_input_shape(self, network):
        """Model should accept correct input shape."""
        model = network.build()
        assert model.input_shape == (None, 30)

    def test_model_output_shape(self, network):
        """Model should output single probability."""
        model = network.build()
        assert model.output_shape == (None, 1)

    def test_model_has_parameters(self, network):
        """Model should have trainable parameters."""
        model = network.build()
        assert model.count_params() > 0

    def test_compile_model(self, network):
        """Model should compile without errors."""
        network.build()
        model = network.compile(learning_rate=0.001, optimizer="adamw")
        assert model.optimizer is not None

    def test_model_predict(self, network):
        """Model should produce predictions."""
        network.build()
        network.compile()
        X = np.random.randn(5, 30).astype(np.float32)
        preds = network.model.predict(X, verbose=0)
        assert preds.shape == (5, 1)
        assert np.all(preds >= 0) and np.all(preds <= 1)

    def test_model_train_single_batch(self, network):
        """Model should train on a single batch without errors."""
        network.build()
        network.compile()
        X = np.random.randn(32, 30).astype(np.float32)
        y = np.random.randint(0, 2, 32).astype(np.float32)
        history = network.model.fit(X, y, epochs=1, verbose=0)
        assert "loss" in history.history

    def test_build_from_trial_params(self):
        """Should build network from trial parameters."""
        params = {
            "n_layers": 4,
            "layer_width_base": 128,
            "dropout_rate": 0.2,
            "l2_reg": 0.001,
            "focal_alpha": 0.8,
            "focal_gamma": 1.5,
        }
        network = FraudDetectionNetwork.build_from_trial_params(params)
        model = network.build()
        assert isinstance(model, tf.keras.Model)

    def test_get_class_weights(self, network):
        """Should compute reasonable class weights."""
        y = np.array([0] * 980 + [1] * 20)
        weights = network.get_class_weights(
            y, {"class_weights": {"auto_balance": True, "fraud_weight_multiplier": 1.5}}
        )
        assert weights is not None
        assert weights[1] > weights[0]  # Fraud weight should be higher

    def test_summary_returns_string(self, network):
        """Summary should return a non-empty string."""
        summary = network.summary()
        assert isinstance(summary, str)
        assert len(summary) > 0

    def test_different_architectures(self):
        """Should handle various architecture configs."""
        configs = [
            {"input_features": 30, "hidden_layers": [32]},
            {"input_features": 10, "hidden_layers": [64, 32]},
            {"input_features": 50, "hidden_layers": [256, 128, 64, 32]},
        ]
        for config in configs:
            net = FraudDetectionNetwork(config)
            model = net.build()
            assert model.input_shape == (None, config["input_features"])


class TestCosineAnnealingSchedule:
    """Tests for the learning rate scheduler."""

    def test_warmup_lr(self):
        """LR should increase during warmup."""
        schedule = CosineAnnealingSchedule(initial_lr=0.001, warmup_epochs=5, total_epochs=100)

        # Create a simple model to attach the callback
        model = tf.keras.Sequential(
            [
                tf.keras.layers.Input(shape=(1,)),
                tf.keras.layers.Dense(1),
            ]
        )
        model.compile(optimizer="adam", loss="mse")
        schedule.set_model(model)

        schedule.on_epoch_begin(0)
        lr_0 = float(
            model.optimizer.learning_rate.numpy()
            if hasattr(model.optimizer.learning_rate, "numpy")
            else tf.keras.backend.get_value(model.optimizer.learning_rate)
        )

        schedule.on_epoch_begin(3)
        lr_3 = float(
            model.optimizer.learning_rate.numpy()
            if hasattr(model.optimizer.learning_rate, "numpy")
            else tf.keras.backend.get_value(model.optimizer.learning_rate)
        )

        assert lr_3 > lr_0
