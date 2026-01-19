"""Random Forest model implementation."""

import logging
from typing import Any, Optional

import numpy as np
import pandas as pd
from sklearn.ensemble import RandomForestClassifier, RandomForestRegressor

from tabpfn_gdsc_benchmark.models.base import BaseModel

logger = logging.getLogger(__name__)


class RandomForestModel(BaseModel):
    """Random Forest model wrapper for classification and regression.

    This class wraps scikit-learn's RandomForestClassifier and RandomForestRegressor
    with a consistent interface.

    Attributes:
        name: Model name (default: "RandomForest").
        task: Either 'classification' or 'regression'.
        params: Model hyperparameters.
    """

    def __init__(
        self,
        task: str = "classification",
        n_estimators: int = 100,
        max_depth: Optional[int] = 10,
        min_samples_split: int = 2,
        min_samples_leaf: int = 1,
        max_features: str = "sqrt",
        random_state: int = 42,
        n_jobs: int = -1,
        **kwargs: Any,
    ) -> None:
        """Initialize Random Forest model.

        Args:
            task: Either 'classification' or 'regression'.
            n_estimators: Number of trees in the forest.
            max_depth: Maximum depth of trees. None for unlimited.
            min_samples_split: Minimum samples required to split a node.
            min_samples_leaf: Minimum samples required at a leaf node.
            max_features: Number of features to consider for best split.
            random_state: Random seed for reproducibility.
            n_jobs: Number of parallel jobs (-1 for all cores).
            **kwargs: Additional parameters passed to the model.
        """
        super().__init__(
            name="RandomForest",
            task=task,
            n_estimators=n_estimators,
            max_depth=max_depth,
            min_samples_split=min_samples_split,
            min_samples_leaf=min_samples_leaf,
            max_features=max_features,
            random_state=random_state,
            n_jobs=n_jobs,
            **kwargs,
        )
        self._init_model()

    def _init_model(self) -> None:
        """Initialize the underlying sklearn model."""
        if self.task == "classification":
            self.model = RandomForestClassifier(**self.params)
        else:
            self.model = RandomForestRegressor(**self.params)

    def fit(
        self,
        X: np.ndarray | pd.DataFrame,
        y: np.ndarray | pd.Series,
    ) -> "RandomForestModel":
        """Fit the Random Forest model.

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

    def get_feature_importance(self) -> np.ndarray:
        """Get feature importances from the trained model.

        Returns:
            Array of feature importances.
        """
        if not self._is_fitted:
            raise ValueError("Model must be fitted before getting feature importances")
        return self.model.feature_importances_
