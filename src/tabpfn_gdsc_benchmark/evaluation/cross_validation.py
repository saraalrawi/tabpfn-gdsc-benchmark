"""Cross-validation utilities for model evaluation."""

import logging
from dataclasses import dataclass, field
from typing import Any, Optional

import numpy as np
import pandas as pd
from sklearn.model_selection import StratifiedKFold, KFold

from tabpfn_gdsc_benchmark.models.base import BaseModel
from tabpfn_gdsc_benchmark.evaluation.metrics import (
    classification_metrics,
    regression_metrics,
)

logger = logging.getLogger(__name__)


@dataclass
class CrossValidationResults:
    """Container for cross-validation results.

    Attributes:
        model_name: Name of the model.
        task: Either 'classification' or 'regression'.
        n_folds: Number of cross-validation folds.
        fold_metrics: List of metric dictionaries for each fold.
        mean_metrics: Mean metrics across folds.
        std_metrics: Standard deviation of metrics across folds.
        predictions: Optional array of out-of-fold predictions.
        probabilities: Optional array of out-of-fold probabilities.
    """

    model_name: str
    task: str
    n_folds: int
    fold_metrics: list[dict[str, float]] = field(default_factory=list)
    mean_metrics: dict[str, float] = field(default_factory=dict)
    std_metrics: dict[str, float] = field(default_factory=dict)
    predictions: Optional[np.ndarray] = None
    probabilities: Optional[np.ndarray] = None

    def to_dict(self) -> dict[str, Any]:
        """Convert results to a dictionary for serialization."""
        return {
            "model_name": self.model_name,
            "task": self.task,
            "n_folds": self.n_folds,
            "fold_metrics": self.fold_metrics,
            "mean_metrics": self.mean_metrics,
            "std_metrics": self.std_metrics,
        }

    def summary(self) -> pd.DataFrame:
        """Get a summary DataFrame of the results."""
        data = []
        for metric_name in self.mean_metrics:
            data.append({
                "metric": metric_name,
                "mean": self.mean_metrics[metric_name],
                "std": self.std_metrics.get(metric_name, 0.0),
            })
        return pd.DataFrame(data)


def cross_validate(
    model_class: type,
    X: np.ndarray | pd.DataFrame,
    y: np.ndarray | pd.Series,
    n_folds: int = 5,
    task: str = "classification",
    random_state: int = 42,
    model_params: Optional[dict[str, Any]] = None,
    return_predictions: bool = True,
) -> CrossValidationResults:
    """Perform cross-validation for a model.

    Args:
        model_class: The model class to instantiate and evaluate.
        X: Feature matrix.
        y: Target vector.
        n_folds: Number of cross-validation folds.
        task: Either 'classification' or 'regression'.
        random_state: Random seed for reproducibility.
        model_params: Optional parameters to pass to the model constructor.
        return_predictions: Whether to return out-of-fold predictions.

    Returns:
        CrossValidationResults containing metrics and optionally predictions.
    """
    # Convert to numpy arrays
    X_arr = X.values if isinstance(X, pd.DataFrame) else X
    y_arr = y.values if isinstance(y, pd.Series) else y

    # Initialize cross-validation splitter
    if task == "classification":
        cv = StratifiedKFold(n_splits=n_folds, shuffle=True, random_state=random_state)
    else:
        cv = KFold(n_splits=n_folds, shuffle=True, random_state=random_state)

    # Initialize storage
    fold_metrics = []
    all_predictions = np.zeros(len(y_arr))
    all_probabilities = None
    if task == "classification":
        all_probabilities = np.zeros((len(y_arr), 2))

    model_params = model_params or {}

    # Create a temporary model to get the name
    temp_model = model_class(task=task, **model_params)
    model_name = temp_model.name

    logger.info(f"Starting {n_folds}-fold cross-validation for {model_name}")

    for fold_idx, (train_idx, val_idx) in enumerate(cv.split(X_arr, y_arr)):
        logger.info(f"Fold {fold_idx + 1}/{n_folds}")

        # Split data
        X_train, X_val = X_arr[train_idx], X_arr[val_idx]
        y_train, y_val = y_arr[train_idx], y_arr[val_idx]

        # Create and train model
        model = model_class(task=task, **model_params)
        model.fit(X_train, y_train)

        # Make predictions
        y_pred = model.predict(X_val)
        all_predictions[val_idx] = y_pred

        # Get probabilities for classification
        y_proba = None
        if task == "classification":
            y_proba = model.predict_proba(X_val)
            if y_proba is not None and all_probabilities is not None:
                all_probabilities[val_idx] = y_proba

        # Calculate metrics
        if task == "classification":
            metrics = classification_metrics(y_val, y_pred, y_proba)
        else:
            metrics = regression_metrics(y_val, y_pred)

        fold_metrics.append(metrics)
        logger.info(f"Fold {fold_idx + 1} metrics: {metrics}")

    # Aggregate metrics
    all_metric_names = set()
    for fm in fold_metrics:
        all_metric_names.update(fm.keys())

    mean_metrics = {}
    std_metrics = {}
    for metric_name in all_metric_names:
        values = [fm.get(metric_name, np.nan) for fm in fold_metrics]
        values = [v for v in values if not np.isnan(v)]
        if values:
            mean_metrics[metric_name] = np.mean(values)
            std_metrics[metric_name] = np.std(values)
        else:
            mean_metrics[metric_name] = np.nan
            std_metrics[metric_name] = np.nan

    logger.info(f"Cross-validation complete. Mean metrics: {mean_metrics}")

    results = CrossValidationResults(
        model_name=model_name,
        task=task,
        n_folds=n_folds,
        fold_metrics=fold_metrics,
        mean_metrics=mean_metrics,
        std_metrics=std_metrics,
    )

    if return_predictions:
        results.predictions = all_predictions
        results.probabilities = all_probabilities

    return results
