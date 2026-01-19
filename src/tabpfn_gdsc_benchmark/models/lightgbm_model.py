"""LightGBM model implementation."""

import logging
from typing import Any, Optional

import lightgbm as lgb
import numpy as np
import pandas as pd

from tabpfn_gdsc_benchmark.models.base import BaseModel

logger = logging.getLogger(__name__)


class LightGBMModel(BaseModel):
    """LightGBM model wrapper for classification and regression.

    Attributes:
        name: Model name (default: "LightGBM").
        task: Either 'classification' or 'regression'.
        params: Model hyperparameters.
    """

    def __init__(
        self,
        task: str = "classification",
        n_estimators: int = 100,
        max_depth: int = 6,
        learning_rate: float = 0.1,
        num_leaves: int = 31,
        subsample: float = 0.8,
        colsample_bytree: float = 0.8,
        min_child_samples: int = 20,
        reg_alpha: float = 0.0,
        reg_lambda: float = 0.0,
        random_state: int = 42,
        n_jobs: int = -1,
        verbosity: int = -1,
        **kwargs: Any,
    ) -> None:
        """Initialize LightGBM model.

        Args:
            task: Either 'classification' or 'regression'.
            n_estimators: Number of boosting iterations.
            max_depth: Maximum tree depth (-1 for no limit).
            learning_rate: Boosting learning rate.
            num_leaves: Maximum number of leaves in one tree.
            subsample: Subsample ratio of training data.
            colsample_bytree: Subsample ratio of columns.
            min_child_samples: Minimum samples in a leaf.
            reg_alpha: L1 regularization.
            reg_lambda: L2 regularization.
            random_state: Random seed.
            n_jobs: Number of parallel threads.
            verbosity: Verbosity level (-1 for silent).
            **kwargs: Additional parameters.
        """
        super().__init__(
            name="LightGBM",
            task=task,
            n_estimators=n_estimators,
            max_depth=max_depth,
            learning_rate=learning_rate,
            num_leaves=num_leaves,
            subsample=subsample,
            colsample_bytree=colsample_bytree,
            min_child_samples=min_child_samples,
            reg_alpha=reg_alpha,
            reg_lambda=reg_lambda,
            random_state=random_state,
            n_jobs=n_jobs,
            verbosity=verbosity,
            **kwargs,
        )
        self._init_model()

    def _init_model(self) -> None:
        """Initialize the underlying LightGBM model."""
        if self.task == "classification":
            self.model = lgb.LGBMClassifier(**self.params)
        else:
            self.model = lgb.LGBMRegressor(**self.params)

    def fit(
        self,
        X: np.ndarray | pd.DataFrame,
        y: np.ndarray | pd.Series,
    ) -> "LightGBMModel":
        """Fit the LightGBM model.

        Args:
            X: Feature matrix of shape (n_samples, n_features).
            y: Target vector of shape (n_samples,).

        Returns:
            Self for method chaining.
        """
        X_arr, y_arr = self._convert_to_numpy(X, y)

        logger.info(f"Fitting {self.name} on {X_arr.shape[0]} samples with {X_arr.shape[1]} features")
        self.model.fit(X_arr, y_arr)
        self._is_fitted = True

        logger.info(f"{self.name} training complete")
        return self

    def predict(self, X: np.ndarray | pd.DataFrame) -> np.ndarray:
        """Make predictions."""
        X_arr, _ = self._convert_to_numpy(X)
        return self.model.predict(X_arr)

    def predict_proba(self, X: np.ndarray | pd.DataFrame) -> Optional[np.ndarray]:
        """Predict class probabilities."""
        if self.task != "classification":
            return None
        X_arr, _ = self._convert_to_numpy(X)
        return self.model.predict_proba(X_arr)

    def get_feature_importance(self) -> np.ndarray:
        """Get feature importances."""
        if not self._is_fitted:
            raise ValueError("Model must be fitted first")
        return self.model.feature_importances_
