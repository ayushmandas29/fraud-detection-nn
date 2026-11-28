"""
Baseline Models for Fraud Detection
Provides standard benchmark models (Logistic Regression, Gradient Boosted Trees)
for rigorous performance comparison against the Deep Neural Network.
"""

import logging
from typing import Dict, Any, Tuple, Optional

import numpy as np
from sklearn.linear_model import LogisticRegression

logger = logging.getLogger(__name__)


def get_baseline_models() -> Dict[str, Any]:
    """
    Returns baseline models: Logistic Regression and Gradient Boosted Trees.
    Attempts to import xgboost or lightgbm; falls back to scikit-learn's
    HistGradientBoostingClassifier (LightGBM equivalent).
    """
    models = {
        "logistic_regression": LogisticRegression(
            class_weight="balanced",
            max_iter=1000,
            random_state=42,
            solver="lbfgs",
        )
    }

    try:
        import xgboost as xgb
        models["xgboost"] = xgb.XGBClassifier(
            n_estimators=100,
            max_depth=6,
            learning_rate=0.1,
            scale_pos_weight=10.0,
            random_state=42,
            eval_metric="aucpr",
        )
    except ImportError:
        try:
            import lightgbm as lgb
            models["lightgbm"] = lgb.LGBMClassifier(
                n_estimators=100,
                learning_rate=0.1,
                class_weight="balanced",
                random_state=42,
            )
        except ImportError:
            from sklearn.ensemble import HistGradientBoostingClassifier
            models["gradient_boosting"] = HistGradientBoostingClassifier(
                max_iter=100,
                class_weight="balanced",
                random_state=42,
            )

    return models


class BaselineRunner:
    """Trains and evaluates baseline models against the same split."""

    def __init__(self, config: Dict[str, Any]):
        self.config = config
        self.models = get_baseline_models()

    def train_and_evaluate(
        self,
        X_train: np.ndarray,
        y_train: np.ndarray,
        X_test: np.ndarray,
        y_test: np.ndarray,
        evaluator,
    ) -> Dict[str, Dict[str, Any]]:
        """
        Train each baseline and evaluate using ModelEvaluator.
        """
        results = {}
        for name, model in self.models.items():
            logger.info(f"Training baseline model: {name}")
            model.fit(X_train, y_train)
            res = evaluator.evaluate(model, X_test, y_test)
            results[name] = res
            logger.info(
                f"  {name} -> PR-AUC: {res['classification_metrics']['auc_pr']:.4f}, "
                f"ROC-AUC: {res['classification_metrics']['auc_roc']:.4f}"
            )
        return results
