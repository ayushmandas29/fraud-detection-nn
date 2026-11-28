"""
Deep Neural Network Architecture for Fraud Detection
Implements a configurable DNN with Focal Loss, batch normalization,
dropout regularization, and cosine annealing learning rate schedule.
"""

import os
import logging
from typing import Dict, Any, Optional, List

import numpy as np
import tensorflow as tf
from tensorflow import keras
from tensorflow.keras import layers, regularizers, callbacks

logger = logging.getLogger(__name__)


def focal_loss(alpha: float = 0.75, gamma: float = 2.0):
    """
    Focal Loss for handling extreme class imbalance.

    Focal loss down-weights easy examples and focuses training on
    hard negatives. Critical for fraud detection where legitimate
    transactions vastly outnumber fraudulent ones.

    Args:
        alpha: Weighting factor for the rare class (fraud).
        gamma: Focusing parameter. Higher values focus more on hard examples.

    Returns:
        Loss function compatible with Keras.
    """

    def focal_loss_fn(y_true, y_pred):
        y_true = tf.cast(y_true, tf.float32)
        y_pred = tf.clip_by_value(y_pred, 1e-7, 1.0 - 1e-7)

        # Binary cross entropy components
        bce_pos = -y_true * tf.math.log(y_pred)
        bce_neg = -(1.0 - y_true) * tf.math.log(1.0 - y_pred)

        # Focal modulation
        p_t = y_true * y_pred + (1.0 - y_true) * (1.0 - y_pred)
        focal_weight = tf.pow(1.0 - p_t, gamma)

        # Alpha balancing
        alpha_weight = y_true * alpha + (1.0 - y_true) * (1.0 - alpha)

        loss = alpha_weight * focal_weight * (bce_pos + bce_neg)
        return tf.reduce_mean(loss)

    return focal_loss_fn


class CosineAnnealingSchedule(callbacks.Callback):
    """
    Cosine annealing learning rate schedule with warm restarts.
    
    Gradually decreases the learning rate following a cosine curve,
    which has been shown to improve convergence and final performance.
    """

    def __init__(
        self,
        initial_lr: float = 0.001,
        min_lr: float = 1e-6,
        warmup_epochs: int = 5,
        total_epochs: int = 100,
    ):
        super().__init__()
        self.initial_lr = initial_lr
        self.min_lr = min_lr
        self.warmup_epochs = warmup_epochs
        self.total_epochs = total_epochs

    def on_epoch_begin(self, epoch, logs=None):
        if epoch < self.warmup_epochs:
            # Linear warmup
            lr = self.initial_lr * (epoch + 1) / self.warmup_epochs
        else:
            # Cosine annealing
            progress = (epoch - self.warmup_epochs) / (
                self.total_epochs - self.warmup_epochs
            )
            lr = self.min_lr + 0.5 * (self.initial_lr - self.min_lr) * (
                1 + np.cos(np.pi * progress)
            )

        if hasattr(self.model.optimizer.learning_rate, "assign"):
            self.model.optimizer.learning_rate.assign(lr)
        else:
            tf.keras.backend.set_value(self.model.optimizer.learning_rate, lr)

        if epoch % 10 == 0:
            logger.info(f"Epoch {epoch}: learning rate = {lr:.8f}")


class FraudDetectionNetwork:
    """
    Deep Neural Network for fraud detection.

    Architecture features:
    - Configurable depth and width
    - Batch normalization for training stability
    - Dropout regularization for generalization
    - LeakyReLU activation with He initialization
    - Focal Loss for class imbalance handling
    - Cosine annealing learning rate schedule
    """

    def __init__(self, config: Dict[str, Any]):
        """
        Initialize the fraud detection network.

        Args:
            config: Model configuration dictionary containing:
                - input_features: Number of input features
                - hidden_layers: List of hidden layer sizes
                - dropout_rate: Dropout probability
                - batch_normalization: Whether to use batch norm
                - l2_regularization: L2 penalty strength
                - focal_loss: Dict with alpha and gamma
        """
        self.config = config
        self.input_features = config.get("input_features", 30)
        self.hidden_layers = config.get("hidden_layers", [512, 256, 128, 64, 32])
        self.dropout_rate = config.get("dropout_rate", 0.3)
        self.use_batch_norm = config.get("batch_normalization", True)
        self.l2_reg = config.get("l2_regularization", 0.001)
        self.kernel_initializer = config.get("kernel_initializer", "he_normal")

        focal_config = config.get("focal_loss", {})
        self.focal_alpha = focal_config.get("alpha", 0.75)
        self.focal_gamma = focal_config.get("gamma", 2.0)

        self.model: Optional[keras.Model] = None

    def build(self) -> keras.Model:
        """
        Build the deep neural network architecture.

        Returns:
            Compiled Keras model ready for training.
        """
        logger.info("Building Fraud Detection DNN")
        logger.info(f"  Input features: {self.input_features}")
        logger.info(f"  Hidden layers: {self.hidden_layers}")
        logger.info(f"  Dropout rate: {self.dropout_rate}")
        logger.info(f"  Batch normalization: {self.use_batch_norm}")
        logger.info(f"  L2 regularization: {self.l2_reg}")

        inputs = layers.Input(
            shape=(self.input_features,), name="transaction_input"
        )
        x = inputs

        # Hidden layers with batch norm and dropout
        for i, units in enumerate(self.hidden_layers):
            x = layers.Dense(
                units,
                kernel_initializer=self.kernel_initializer,
                kernel_regularizer=regularizers.l2(self.l2_reg),
                name=f"dense_{i}",
            )(x)

            if self.use_batch_norm:
                x = layers.BatchNormalization(name=f"bn_{i}")(x)

            x = layers.LeakyReLU(negative_slope=0.1, name=f"leaky_relu_{i}")(x)

            x = layers.Dropout(self.dropout_rate, name=f"dropout_{i}")(x)

        # Output layer
        outputs = layers.Dense(
            1,
            activation="sigmoid",
            kernel_initializer="glorot_uniform",
            name="fraud_output",
        )(x)

        self.model = keras.Model(
            inputs=inputs, outputs=outputs, name="fraud_detection_dnn"
        )

        logger.info(f"Model built: {self.model.count_params():,} parameters")

        return self.model

    def compile(
        self,
        learning_rate: float = 0.001,
        optimizer: str = "adamw",
    ) -> keras.Model:
        """
        Compile the model with optimizer and loss function.

        Args:
            learning_rate: Initial learning rate.
            optimizer: Optimizer name ('adam', 'adamw').

        Returns:
            Compiled Keras model.
        """
        if self.model is None:
            self.build()

        # Select optimizer
        if optimizer == "adamw":
            opt = keras.optimizers.AdamW(
                learning_rate=learning_rate,
                weight_decay=0.0001,
            )
        else:
            opt = keras.optimizers.Adam(learning_rate=learning_rate)

        # Compile with focal loss
        self.model.compile(
            optimizer=opt,
            loss=focal_loss(alpha=self.focal_alpha, gamma=self.focal_gamma),
            metrics=[
                keras.metrics.BinaryAccuracy(name="accuracy"),
                keras.metrics.AUC(name="auc", curve="ROC"),
                keras.metrics.AUC(name="auc_pr", curve="PR"),
                keras.metrics.Precision(name="precision"),
                keras.metrics.Recall(name="recall"),
            ],
        )

        logger.info(
            f"Model compiled with {optimizer} (lr={learning_rate}), focal loss"
        )

        return self.model

    def get_callbacks(
        self,
        training_config: Dict[str, Any],
    ) -> List[callbacks.Callback]:
        """
        Create training callbacks.

        Args:
            training_config: Training configuration dictionary.

        Returns:
            List of Keras callbacks.
        """
        cb_list = []

        # Early stopping
        es_config = training_config.get("early_stopping", {})
        if es_config.get("enabled", True):
            cb_list.append(
                callbacks.EarlyStopping(
                    monitor=es_config.get("monitor", "val_auc"),
                    patience=es_config.get("patience", 10),
                    min_delta=es_config.get("min_delta", 0.0001),
                    mode=es_config.get("mode", "max"),
                    restore_best_weights=es_config.get(
                        "restore_best_weights", True
                    ),
                    verbose=1,
                )
            )

        # Model checkpoint
        ckpt_config = training_config.get("checkpoint", {})
        if ckpt_config.get("enabled", True):
            save_path = ckpt_config.get(
                "save_path", "models/checkpoints/best.keras"
            )
            if save_path.endswith("/") or save_path.endswith("\\") or (os.path.exists(save_path) and os.path.isdir(save_path)):
                save_path = os.path.join(save_path, "best.keras")
            os.makedirs(os.path.dirname(os.path.abspath(save_path)), exist_ok=True)

            cb_list.append(
                callbacks.ModelCheckpoint(
                    filepath=save_path,
                    monitor=ckpt_config.get("monitor", "val_auc_pr"),
                    save_best_only=ckpt_config.get("save_best_only", True),
                    mode="max",
                    verbose=1,
                )
            )

        # Learning rate schedule (mutually exclusive to avoid conflict)
        lr_config = training_config.get("lr_schedule", {})
        lr_type = lr_config.get("type", "cosine_annealing")

        if lr_type == "cosine_annealing":
            cb_list.append(
                CosineAnnealingSchedule(
                    initial_lr=training_config.get("learning_rate", 0.001),
                    min_lr=lr_config.get("min_lr", 1e-6),
                    warmup_epochs=lr_config.get("warmup_epochs", 5),
                    total_epochs=training_config.get("epochs", 100),
                )
            )
        elif lr_type == "reduce_on_plateau":
            cb_list.append(
                callbacks.ReduceLROnPlateau(
                    monitor="val_loss",
                    factor=lr_config.get("factor", 0.5),
                    patience=lr_config.get("patience", 5),
                    min_lr=lr_config.get("min_lr", 1e-7),
                    verbose=1,
                )
            )

        # TensorBoard logging
        cb_list.append(
            callbacks.TensorBoard(
                log_dir="logs/tensorboard",
                histogram_freq=1,
                write_graph=True,
            )
        )

        logger.info(f"Created {len(cb_list)} training callbacks (LR scheduler: {lr_type})")
        return cb_list

    def get_class_weights(
        self,
        y_train: np.ndarray,
        training_config: Dict[str, Any],
    ) -> Optional[Dict[int, float]]:
        """
        Compute class weights for imbalanced training.
        When using Focal Loss, auto_balance defaults to False to prevent
        double-compensating for class imbalance.

        Args:
            y_train: Training labels.
            training_config: Training configuration.

        Returns:
            Dictionary mapping class indices to weights, or None.
        """
        cw_config = training_config.get("class_weights", {})
        if not cw_config.get("auto_balance", False):
            logger.info("Class weights disabled (using Focal Loss for imbalance).")
            return None

        n_samples = len(y_train)
        n_fraud = int(y_train.sum())
        n_legit = n_samples - n_fraud

        # Balanced class weights
        weight_legit = n_samples / (2.0 * n_legit)
        weight_fraud = n_samples / (2.0 * n_fraud)

        # Apply multiplier
        multiplier = cw_config.get("fraud_weight_multiplier", 1.5)
        weight_fraud *= multiplier

        weights = {0: weight_legit, 1: weight_fraud}
        logger.info(
            f"Class weights: legitimate={weight_legit:.4f}, "
            f"fraud={weight_fraud:.4f}"
        )

        return weights

    def summary(self) -> str:
        """Get model summary as string."""
        if self.model is None:
            self.build()

        string_list = []
        self.model.summary(print_fn=lambda x: string_list.append(x))
        return "\n".join(string_list)

    def save(self, filepath: str) -> None:
        """Save the model to disk."""
        if self.model is None:
            raise RuntimeError("No model to save. Build and train first.")
        self.model.save(filepath)
        logger.info(f"Model saved to {filepath}")

    def load(self, filepath: str, compile: bool = False) -> keras.Model:
        """
        Load a previously saved model.

        Args:
            filepath: Path to saved model.
            compile: Whether to compile the model after loading. Defaults to False for inference.

        Returns:
            Loaded Keras model.
        """
        self.model = keras.models.load_model(
            filepath,
            custom_objects={
                "focal_loss_fn": focal_loss(
                    alpha=self.focal_alpha, gamma=self.focal_gamma
                )
            },
            compile=compile,
        )
        logger.info(f"Model loaded from {filepath} (compile={compile})")
        return self.model

    @staticmethod
    def build_from_trial_params(
        params: Dict[str, Any], input_features: int = 30
    ) -> "FraudDetectionNetwork":
        """
        Build a network from hyperparameter trial parameters.

        Used by the hyperparameter tuner to create models with
        different configurations during optimization.

        Args:
            params: Dictionary of hyperparameters from Optuna trial.
            input_features: Number of input features.

        Returns:
            Configured FraudDetectionNetwork instance.
        """
        n_layers = params.get("n_layers", 5)
        base_width = params.get("layer_width_base", 256)

        # Create decreasing layer widths
        hidden_layers = [
            max(32, base_width // (2 ** i)) for i in range(n_layers)
        ]

        config = {
            "input_features": input_features,
            "hidden_layers": hidden_layers,
            "dropout_rate": params.get("dropout_rate", 0.3),
            "batch_normalization": True,
            "l2_regularization": params.get("l2_reg", 0.001),
            "kernel_initializer": "he_normal",
            "focal_loss": {
                "alpha": params.get("focal_alpha", 0.75),
                "gamma": params.get("focal_gamma", 2.0),
            },
        }

        return FraudDetectionNetwork(config)
