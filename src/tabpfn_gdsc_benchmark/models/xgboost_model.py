"""XGBoost model implementation."""

import logging
from typing import Any, Optional

import numpy as np
import pandas as pd
import xgboost as xgb

from tabpfn_gdsc_benchmark.models.base import BaseModel

logger = logging.getLogger(__name__)


class XGBoostModel(BaseModel):
    """XGBoost model wrapper for classification and regression.

    This class wraps XGBoost's XGBClassifier and XGBRegressor
    with a consistent interface.

    Attributes:
        name: Model name (default: "XGBoost").
        task: Either 'classification' or 'regression'.
        params: Model hyperparameters.
    """

    def __init__(
        self,
        task: str = "classification",
        n_estimators: int = 100,
        max_depth: int = 6,
        learning_rate: float = 0.1,
        subsample: float = 0.8,
        colsample_bytree: float = 0.8,
        min_child_weight: int = 1,
        gamma: float = 0.0,
        reg_alpha: float = 0.0,
        reg_lambda: float = 1.0,
        random_state: int = 42,
        n_jobs: int = -1,
        verbosity: int = 0,
        **kwargs: Any,
    ) -> None:
        """Initialize XGBoost model.

        Args:
            task: Either 'classification' or 'regression'.
            n_estimators: Number of boosting rounds.
            max_depth: Maximum tree depth.
            learning_rate: Boosting learning rate (eta).
            subsample: Subsample ratio of training instances.
            colsample_bytree: Subsample ratio of columns for each tree.
            min_child_weight: Minimum sum of instance weight in a child.
            gamma: Minimum loss reduction for a split.
            reg_alpha: L1 regularization term.
            reg_lambda: L2 regularization term.
            random_state: Random seed for reproducibility.
            n_jobs: Number of parallel threads.
            verbosity: Verbosity level (0=silent).
            **kwargs: Additional parameters passed to the model.
        """
        super().__init__(
            name="XGBoost",
            task=task,
            n_estimators=n_estimators,
            max_depth=max_depth,
            learning_rate=learning_rate,
            subsample=subsample,
            colsample_bytree=colsample_bytree,
            min_child_weight=min_child_weight,
            gamma=gamma,
            reg_alpha=reg_alpha,
            reg_lambda=reg_lambda,
            random_state=random_state,
            n_jobs=n_jobs,
            verbosity=verbosity,
            **kwargs,
        )
        self._init_model()

    def _init_model(self) -> None:
        """Initialize the underlying XGBoost model."""
        if self.task == "classification":
            self.model = xgb.XGBClassifier(
                **self.params,
                use_label_encoder=False,
                eval_metric="logloss",
            )
        else:
            self.model = xgb.XGBRegressor(
                **self.params,
                eval_metric="rmse",
            )

    def fit(
        self,
        X: np.ndarray | pd.DataFrame,
        y: np.ndarray | pd.Series,
        eval_set: Optional[list[tuple]] = None,
        early_stopping_rounds: Optional[int] = None,
    ) -> "XGBoostModel":
        """Fit the XGBoost model.

        Args:
            X: Feature matrix of shape (n_samples, n_features).
            y: Target vector of shape (n_samples,).
            eval_set: List of (X, y) tuples for evaluation during training.
            early_stopping_rounds: Stop if no improvement for this many rounds.

        Returns:
            Self for method chaining.
        """
        X_arr, y_arr = self._convert_to_numpy(X, y)

        logger.info(f"Fitting {self.name} on {X_arr.shape[0]} samples with {X_arr.shape[1]} features")

        fit_params = {}
        if eval_set is not None:
            fit_params["eval_set"] = eval_set
        if early_stopping_rounds is not None:
            fit_params["early_stopping_rounds"] = early_stopping_rounds

        self.model.fit(X_arr, y_arr, **fit_params)
        self._is_fitted = True

        logger.info(f"{self.name} training complete")
        return self

    def predict(self, X: np.ndarray | pd.DataFrame) -> np.ndarray:
        """Make predictions.

        Args:
            X: Feature matrix of shape (n_samples, n_features).

        Returns:
            Predictions of shape (n_samples,).
        """
        X_arr, _ = self._convert_to_numpy(X)
        return self.model.predict(X_arr)

    def predict_proba(self, X: np.ndarray | pd.DataFrame) -> Optional[np.ndarray]:
        """Predict class probabilities.

        Args:
            X: Feature matrix of shape (n_samples, n_features).

        Returns:
            Class probabilities of shape (n_samples, n_classes) for classification,
            None for regression.
        """
        if self.task != "classification":
            return None

        X_arr, _ = self._convert_to_numpy(X)
        return self.model.predict_proba(X_arr)

    def get_feature_importance(self, importance_type: str = "gain") -> np.ndarray:
        """Get feature importances from the trained model.

        Args:
            importance_type: Type of importance ('weight', 'gain', 'cover').

        Returns:
            Array of feature importances.
        """
        if not self._is_fitted:
            raise ValueError("Model must be fitted before getting feature importances")
        return self.model.feature_importances_
