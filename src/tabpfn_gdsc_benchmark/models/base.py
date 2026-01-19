"""Base model interface for all ML models."""

from abc import ABC, abstractmethod
from typing import Any, Optional

import numpy as np
import pandas as pd


class BaseModel(ABC):
    """Abstract base class for all machine learning models.

    This class defines the interface that all model implementations must follow,
    ensuring consistent API across different model types.

    Attributes:
        name: Human-readable name of the model.
        task: Either 'classification' or 'regression'.
        params: Dictionary of model hyperparameters.
        model: The underlying model instance.
    """

    def __init__(
        self,
        name: str,
        task: str = "classification",
        **params: Any,
    ) -> None:
        """Initialize the base model.

        Args:
            name: Human-readable name for the model.
            task: Either 'classification' or 'regression'.
            **params: Model-specific hyperparameters.
        """
        self.name = name
        self.task = task
        self.params = params
        self.model: Any = None
        self._is_fitted = False

    @abstractmethod
    def fit(
        self,
        X: np.ndarray | pd.DataFrame,
        y: np.ndarray | pd.Series,
    ) -> "BaseModel":
        """Fit the model to training data.

        Args:
            X: Feature matrix of shape (n_samples, n_features).
            y: Target vector of shape (n_samples,).

        Returns:
            Self for method chaining.
        """
        pass

    @abstractmethod
    def predict(self, X: np.ndarray | pd.DataFrame) -> np.ndarray:
        """Make predictions on new data.

        Args:
            X: Feature matrix of shape (n_samples, n_features).

        Returns:
            Predictions of shape (n_samples,).
            For classification: class labels.
            For regression: continuous values.
        """
        pass

    @abstractmethod
    def predict_proba(self, X: np.ndarray | pd.DataFrame) -> Optional[np.ndarray]:
        """Predict class probabilities (classification only).

        Args:
            X: Feature matrix of shape (n_samples, n_features).

        Returns:
            Class probabilities of shape (n_samples, n_classes) for classification,
            or None for regression.
        """
        pass

    def get_params(self) -> dict[str, Any]:
        """Get model hyperparameters.

        Returns:
            Dictionary of hyperparameters.
        """
        return self.params.copy()

    def set_params(self, **params: Any) -> "BaseModel":
        """Set model hyperparameters.

        Args:
            **params: Hyperparameters to set.

        Returns:
            Self for method chaining.
        """
        self.params.update(params)
        return self

    def _convert_to_numpy(
        self,
        X: np.ndarray | pd.DataFrame,
        y: Optional[np.ndarray | pd.Series] = None,
    ) -> tuple[np.ndarray, Optional[np.ndarray]]:
        """Convert pandas objects to numpy arrays.

        Args:
            X: Feature matrix.
            y: Optional target vector.

        Returns:
            Tuple of (X_array, y_array) as numpy arrays.
        """
        X_arr = X.values if isinstance(X, pd.DataFrame) else X
        y_arr = y.values if isinstance(y, pd.Series) else y
        return X_arr, y_arr

    def __repr__(self) -> str:
        """Return string representation of the model."""
        return f"{self.__class__.__name__}(name='{self.name}', task='{self.task}')"
