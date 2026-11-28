"""
Model Evaluation Module
Comprehensive evaluation with cost-sensitive metrics, threshold tuning,
and detailed classification reporting for fraud detection.
"""

import os
import logging
import json
from typing import Dict, Any, Optional, Tuple, List

import numpy as np
from sklearn.metrics import (
    accuracy_score,
    precision_score,
    recall_score,
    f1_score,
    roc_auc_score,
    average_precision_score,
    confusion_matrix,
    classification_report,
    precision_recall_curve,
    roc_curve,
    brier_score_loss,
)

logger = logging.getLogger(__name__)


class ModelEvaluator:
    """
    Comprehensive model evaluation for fraud detection.
    
    Computes standard classification metrics plus cost-sensitive
    metrics that account for the financial impact of false negatives
    (missed fraud) vs false positives (false alarms).
    """

    def __init__(self, config: Dict[str, Any]):
        """
        Initialize the evaluator.

        Args:
            config: Evaluation configuration dictionary.
        """
        self.config = config
        self.threshold = config.get("threshold", 0.5)
        self.threshold_tuning = config.get("threshold_tuning", True)
        self.threshold_path = config.get("threshold_path", "reports/threshold.json")
        self.cost_matrix = config.get("cost_matrix", {
            "false_positive_cost": 10,
            "false_negative_cost": 122,  # realistic placeholder (~avg fraud transaction amount)
        })
        self.reports_path = config.get("reports_path", "reports/")

    def tune_threshold_on_validation(
        self,
        y_val: np.ndarray,
        y_val_proba: np.ndarray,
        save_path: Optional[str] = None,
    ) -> float:
        """
        Tune decision threshold strictly on validation data to prevent data leakage.
        
        Args:
            y_val: Validation true labels.
            y_val_proba: Model predicted probabilities on validation set.
            save_path: Optional path to save reports/threshold.json.

        Returns:
            Optimal threshold minimizing total expected cost.
        """
        best_t = self._find_optimal_threshold(y_val, y_val_proba)
        self.threshold = best_t
        logger.info(f"Threshold tuned on validation set: {self.threshold:.4f}")

        out_path = save_path or self.threshold_path
        if out_path:
            os.makedirs(os.path.dirname(os.path.abspath(out_path)), exist_ok=True)
            with open(out_path, "w") as f:
                json.dump({
                    "threshold": round(self.threshold, 4),
                    "tuned_on": "validation",
                    "metric": "cost_minimization",
                    "fp_cost": self.cost_matrix["false_positive_cost"],
                    "fn_cost": self.cost_matrix["false_negative_cost"],
                }, f, indent=2)
            logger.info(f"Optimal threshold saved to {out_path}")

        return self.threshold

    def evaluate(
        self,
        model,
        X_test: np.ndarray,
        y_test: np.ndarray,
        threshold: Optional[float] = None,
    ) -> Dict[str, Any]:
        """
        Run full evaluation suite on the model.
        The decision threshold is applied without re-tuning on the test set.

        Args:
            model: Trained Keras model or scikit-learn model.
            X_test: Test feature matrix.
            y_test: True test labels.
            threshold: Optional override for decision threshold. If None,
                       loads from threshold_path if it exists, otherwise uses self.threshold.

        Returns:
            Dictionary with all evaluation metrics and reports.
        """
        logger.info("=" * 60)
        logger.info("MODEL EVALUATION")
        logger.info("=" * 60)

        # Get predictions
        if hasattr(model, "predict_proba"):
            y_pred_proba = model.predict_proba(X_test)[:, 1]
        else:
            y_pred_proba = model.predict(X_test, verbose=0).flatten()

        # Load threshold from file or parameter (never tune on test set)
        if threshold is not None:
            self.threshold = threshold
        elif os.path.exists(self.threshold_path):
            try:
                with open(self.threshold_path, "r") as f:
                    data = json.load(f)
                    self.threshold = float(data.get("threshold", self.threshold))
                    logger.info(f"Loaded decision threshold from {self.threshold_path}: {self.threshold:.4f}")
            except Exception as e:
                logger.warning(f"Could not load threshold from {self.threshold_path}: {e}")

        y_pred = (y_pred_proba >= self.threshold).astype(int)

        # Compute metrics
        results = {}
        results["threshold"] = float(self.threshold)
        results["classification_metrics"] = self._compute_classification_metrics(
            y_test, y_pred, y_pred_proba
        )
        results["confusion_matrix"] = self._compute_confusion_matrix(
            y_test, y_pred
        )
        results["cost_analysis"] = self._compute_cost_analysis(
            y_test, y_pred
        )
        results["classification_report"] = classification_report(
            y_test, y_pred, target_names=["Legitimate", "Fraud"]
        )

        # Log results
        self._log_results(results)

        return results

        # Log results
        self._log_results(results)

        return results

    def _compute_classification_metrics(
        self,
        y_true: np.ndarray,
        y_pred: np.ndarray,
        y_pred_proba: np.ndarray,
    ) -> Dict[str, float]:
        """Compute standard classification metrics."""
        metrics = {
            "accuracy": float(accuracy_score(y_true, y_pred)),
            "precision": float(precision_score(y_true, y_pred, zero_division=0)),
            "recall": float(recall_score(y_true, y_pred, zero_division=0)),
            "f1_score": float(f1_score(y_true, y_pred, zero_division=0)),
            "auc_roc": float(roc_auc_score(y_true, y_pred_proba)),
            "auc_pr": float(average_precision_score(y_true, y_pred_proba)),
            "brier_score": float(brier_score_loss(y_true, y_pred_proba)),
        }

        # Specificity (true negative rate)
        tn, fp, fn, tp = confusion_matrix(y_true, y_pred).ravel()
        metrics["specificity"] = float(tn / (tn + fp)) if (tn + fp) > 0 else 0.0
        metrics["negative_predictive_value"] = (
            float(tn / (tn + fn)) if (tn + fn) > 0 else 0.0
        )

        return metrics

    def _compute_confusion_matrix(
        self,
        y_true: np.ndarray,
        y_pred: np.ndarray,
    ) -> Dict[str, int]:
        """Compute and structure confusion matrix."""
        tn, fp, fn, tp = confusion_matrix(y_true, y_pred).ravel()
        return {
            "true_negatives": int(tn),
            "false_positives": int(fp),
            "false_negatives": int(fn),
            "true_positives": int(tp),
            "total_samples": int(tn + fp + fn + tp),
        }

    def _compute_cost_analysis(
        self,
        y_true: np.ndarray,
        y_pred: np.ndarray,
    ) -> Dict[str, Any]:
        """
        Compute cost-sensitive analysis for the evaluated dataset.
        Financial impact uses configurable cost matrix for false positives and false negatives.
        No unverified annual extrapolation multipliers are applied.
        """
        tn, fp, fn, tp = confusion_matrix(y_true, y_pred).ravel()

        fp_cost = self.cost_matrix["false_positive_cost"]
        fn_cost = self.cost_matrix["false_negative_cost"]

        total_fp_cost = int(fp) * fp_cost
        total_fn_cost = int(fn) * fn_cost
        total_cost = total_fp_cost + total_fn_cost

        # Savings vs no model (baseline where all transactions pass without interception)
        total_fraud = int(y_true.sum())
        no_model_cost = total_fraud * fn_cost
        savings = no_model_cost - total_cost
        savings_pct = (savings / no_model_cost * 100) if no_model_cost > 0 else 0.0

        return {
            "false_positive_cost_per_event": fp_cost,
            "false_negative_cost_per_event": fn_cost,
            "total_false_positive_cost": total_fp_cost,
            "total_false_negative_cost": total_fn_cost,
            "total_cost": total_cost,
            "cost_without_model": no_model_cost,
            "savings": savings,
            "savings_percentage": round(savings_pct, 2),
        }

    def _find_optimal_threshold(
        self,
        y_true: np.ndarray,
        y_pred_proba: np.ndarray,
    ) -> float:
        """
        Find the optimal classification threshold.
        Optimizes the threshold by minimizing total cost on the given split.
        """
        thresholds = np.linspace(0.01, 0.99, 100)
        best_threshold = 0.5
        min_cost = float("inf")

        fp_cost = self.cost_matrix["false_positive_cost"]
        fn_cost = self.cost_matrix["false_negative_cost"]

        for t in thresholds:
            y_pred = (y_pred_proba >= t).astype(int)
            tn, fp, fn, tp = confusion_matrix(y_true, y_pred).ravel()

            total_cost = int(fp) * fp_cost + int(fn) * fn_cost

            if total_cost < min_cost:
                min_cost = total_cost
                best_threshold = t

        logger.info(
            f"Threshold tuning: optimal={best_threshold:.4f}, "
            f"min_cost=${min_cost:,.0f}"
        )

        return float(best_threshold)

    def _log_results(self, results: Dict[str, Any]) -> None:
        """Log evaluation results in a formatted way."""
        metrics = results["classification_metrics"]
        cm = results["confusion_matrix"]
        cost = results["cost_analysis"]

        logger.info("\n📊 Classification Metrics:")
        logger.info(f"  Accuracy:    {metrics['accuracy']:.4f}")
        logger.info(f"  Precision:   {metrics['precision']:.4f}")
        logger.info(f"  Recall:      {metrics['recall']:.4f}")
        logger.info(f"  F1 Score:    {metrics['f1_score']:.4f}")
        logger.info(f"  AUC-ROC:     {metrics['auc_roc']:.4f}")
        logger.info(f"  AUC-PR:      {metrics['auc_pr']:.4f}")
        logger.info(f"  Brier Score: {metrics.get('brier_score', 0.0):.4f}")

        logger.info("\n📋 Confusion Matrix:")
        logger.info(f"  True Negatives:  {cm['true_negatives']:,}")
        logger.info(f"  False Positives: {cm['false_positives']:,}")
        logger.info(f"  False Negatives: {cm['false_negatives']:,}")
        logger.info(f"  True Positives:  {cm['true_positives']:,}")

        logger.info("\n💰 Cost Analysis:")
        logger.info(f"  FP Cost (total): ${cost['total_false_positive_cost']:,.0f}")
        logger.info(f"  FN Cost (total): ${cost['total_false_negative_cost']:,.0f}")
        logger.info(f"  Total Cost:      ${cost['total_cost']:,.0f}")
        logger.info(f"  Savings:         ${cost['savings']:,.0f} ({cost['savings_percentage']:.1f}%)")

        logger.info(f"\n{results['classification_report']}")

    def save_report(
        self,
        results: Dict[str, Any],
        filepath: Optional[str] = None,
    ) -> None:
        """
        Save evaluation report to JSON file.

        Args:
            results: Evaluation results dictionary.
            filepath: Optional output path.
        """
        if filepath is None:
            os.makedirs(self.reports_path, exist_ok=True)
            filepath = os.path.join(self.reports_path, "evaluation_report.json")

        # Remove non-serializable classification report string
        serializable = {
            k: v for k, v in results.items()
            if k != "classification_report"
        }
        serializable["classification_report_text"] = results.get(
            "classification_report", ""
        )

        with open(filepath, "w") as f:
            json.dump(serializable, f, indent=2, default=str)

        logger.info(f"Evaluation report saved to {filepath}")

    @staticmethod
    def compare_models(
        results_list: List[Dict[str, Any]],
        model_names: List[str],
    ) -> str:
        """
        Compare multiple model evaluation results.

        Args:
            results_list: List of evaluation result dictionaries.
            model_names: Names for each model.

        Returns:
            Formatted comparison table string.
        """
        header = f"{'Model':<20} {'Accuracy':<10} {'Precision':<10} {'Recall':<10} {'F1':<10} {'AUC-ROC':<10} {'Savings':<15}"
        separator = "-" * len(header)

        lines = [separator, header, separator]

        for name, results in zip(model_names, results_list):
            m = results["classification_metrics"]
            c = results["cost_analysis"]
            lines.append(
                f"{name:<20} "
                f"{m['accuracy']:<10.4f} "
                f"{m['precision']:<10.4f} "
                f"{m['recall']:<10.4f} "
                f"{m['f1_score']:<10.4f} "
                f"{m['auc_roc']:<10.4f} "
                f"${c['savings']:>12,.0f}"
            )

        lines.append(separator)
        return "\n".join(lines)
