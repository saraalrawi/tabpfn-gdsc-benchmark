"""Evaluation metrics for classification and regression tasks."""

import logging
from typing import Any, Optional

import numpy as np
from sklearn.metrics import (
    accuracy_score,
    precision_score,
    recall_score,
    f1_score,
    roc_auc_score,
    average_precision_score,
    matthews_corrcoef,
    balanced_accuracy_score,
    mean_squared_error,
    mean_absolute_error,
    r2_score,
)

logger = logging.getLogger(__name__)


def classification_metrics(
    y_true: np.ndarray,
    y_pred: np.ndarray,
    y_proba: Optional[np.ndarray] = None,
) -> dict[str, float]:
    """Calculate classification metrics.

    Args:
        y_true: True labels.
        y_pred: Predicted labels.
        y_proba: Predicted probabilities (optional, for AUC metrics).

    Returns:
        Dictionary of metric names to values.
    """
    metrics = {}

    # Basic metrics
    metrics["accuracy"] = accuracy_score(y_true, y_pred)
    metrics["balanced_accuracy"] = balanced_accuracy_score(y_true, y_pred)
    metrics["precision"] = precision_score(y_true, y_pred, average="binary", zero_division=0)
    metrics["recall"] = recall_score(y_true, y_pred, average="binary", zero_division=0)
    metrics["f1"] = f1_score(y_true, y_pred, average="binary", zero_division=0)
    metrics["mcc"] = matthews_corrcoef(y_true, y_pred)

    # Probability-based metrics (if probabilities are provided)
    if y_proba is not None:
        try:
            # Handle both binary and multi-class probabilities
            if y_proba.ndim == 2:
                # Use probability of positive class for binary classification
                proba_positive = y_proba[:, 1] if y_proba.shape[1] == 2 else y_proba
            else:
                proba_positive = y_proba

            metrics["roc_auc"] = roc_auc_score(y_true, proba_positive)
            metrics["pr_auc"] = average_precision_score(y_true, proba_positive)
        except ValueError as e:
            logger.warning(f"Could not compute AUC metrics: {e}")
            metrics["roc_auc"] = np.nan
            metrics["pr_auc"] = np.nan

    return metrics


def regression_metrics(
    y_true: np.ndarray,
    y_pred: np.ndarray,
) -> dict[str, float]:
    """Calculate regression metrics.

    Args:
        y_true: True values.
        y_pred: Predicted values.

    Returns:
        Dictionary of metric names to values.
    """
    metrics = {}

    metrics["mse"] = mean_squared_error(y_true, y_pred)
    metrics["rmse"] = np.sqrt(metrics["mse"])
    metrics["mae"] = mean_absolute_error(y_true, y_pred)
    metrics["r2"] = r2_score(y_true, y_pred)

    # Pearson correlation
    if len(y_true) > 1:
        correlation = np.corrcoef(y_true, y_pred)[0, 1]
        metrics["pearson_r"] = correlation if not np.isnan(correlation) else 0.0
    else:
        metrics["pearson_r"] = 0.0

    return metrics
